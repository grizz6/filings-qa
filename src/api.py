"""HTTP API for the Q&A system.

  GET  /health   settings and whether the secrets are configured (never their values)
  POST /ask      {"question": "...", "settings": {...}} -> answer, citations, sources, latency
                 (each source: id, ticker, score, link, snippet and the full passage text)
                 (settings, all optional: companies, sectors, passages, rerank, detail;
                 src/settings.py)
  GET  /risk-map  risk topics x companies: best passage and similarity per cell (no LLM)
  POST /risk-map  same, with extra topics {"topics": {"name": "description"}}
  GET  /companies  each company's sector, latest 10-K date and link, and indexed passages
  GET  /changes   how much each company's Risk Factors changed since its previous 10-K
  GET  /changes/{ticker}  that company's new, removed and reworded paragraphs
  GET  /stats    monitoring summary of the question log (?days=14)

Every question is logged (src/monitor.py). A daily cap protects the free Gemini quota.

Run:  uvicorn src.api:app --port 8000      (then open http://localhost:8000/docs)
"""

from __future__ import annotations

import os
import sys
import time
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import monitor, risk_map
from src import settings as search_settings
from src.config import load_config
from src.llm import LLMError

SNIPPET_CHARS = 300
STATS_MAX_DAYS = 90


class RiskMapRequest(BaseModel):
    """Extra topics for the risk map, name -> description, on top of config.yaml's."""

    topics: dict[str, str] = Field(default_factory=dict, max_length=risk_map.MAX_TOPICS)


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    settings: search_settings.SearchSettings = Field(default_factory=search_settings.SearchSettings)


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS].rstrip() + "…"


def _default_log():
    from src.index import db_url

    try:
        return monitor.PgLog(db_url())
    except Exception as exc:  # no database configured: keep answering, log in memory
        print(f"WARNING: question log is in memory only ({exc})", file=sys.stderr)
        return monitor.MemoryLog()


def create_app(
    answer_fn=None,
    log=None,
    cfg: dict | None = None,
    best_fn=None,
    changes_store=None,
    overview_fn=None,
) -> FastAPI:
    cfg = cfg or load_config()
    app_cfg = cfg["app"]
    if answer_fn is None:
        from src.answer import answer

        def answer_fn(question, chosen=None):
            chosen = chosen or search_settings.SearchSettings()
            return answer(
                question,
                search_settings.apply(chosen, cfg),
                tickers=search_settings.companies_to_search(chosen, question, cfg),
                detail=chosen.detail,
            )

    log = log if log is not None else _default_log()
    app = FastAPI(title="Filings Q&A", description=__doc__.split("\n")[0])

    def record(question, status, latency_ms, result=None, error=None):
        chunks = (result or {}).get("chunks", [])
        try:
            log.add(
                {
                    "question": question,
                    "tickers": list(dict.fromkeys(c["ticker"] for c in chunks)),
                    "status": status,
                    "n_citations": len((result or {}).get("citations", [])),
                    "top_score": max((c["score"] for c in chunks), default=None),
                    "latency_ms": latency_ms,
                    "model": cfg["llm"]["model"],
                    "error": error,
                }
            )
        except Exception as exc:  # monitoring must never break answering
            print(f"WARNING: could not log question: {exc}", file=sys.stderr)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": cfg["llm"]["model"],
            "top_k": cfg["retrieval"]["top_k"],
            "llm_key_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "db_configured": bool(os.environ.get("SUPABASE_DB_URL", "").strip()),
        }

    @app.post("/ask")
    def ask(req: AskRequest):
        question = req.question.strip()
        if len(question) > app_cfg["max_question_chars"]:
            raise HTTPException(
                422, f"Questions are limited to {app_cfg['max_question_chars']} characters."
            )
        if unknown := search_settings.unknown_companies(req.settings, cfg):
            raise HTTPException(422, f"Unknown companies: {', '.join(unknown)}.")
        if unknown := search_settings.unknown_sectors(req.settings, cfg):
            raise HTTPException(422, f"Unknown sectors: {', '.join(unknown)}.")
        today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            asked_today = log.count_since(today)
        except Exception as exc:
            print(f"WARNING: could not read the question log: {exc}", file=sys.stderr)
            asked_today = 0
        if asked_today >= app_cfg["max_questions_per_day"]:
            raise HTTPException(
                429, "The demo's daily limit of questions is reached. Try again tomorrow (UTC)."
            )

        start = time.perf_counter()
        elapsed = lambda: int((time.perf_counter() - start) * 1000)  # noqa: E731
        try:
            result = answer_fn(question, req.settings)
        except LLMError as exc:
            record(question, "error", elapsed(), error=str(exc)[:300])
            if "quota" in str(exc).lower():
                raise HTTPException(
                    503, "The free Gemini quota is used up for today. Try again tomorrow."
                ) from None
            raise HTTPException(
                503, "The language model is unavailable right now. Try again in a minute."
            ) from None
        except Exception as exc:
            record(question, "error", elapsed(), error=f"{type(exc).__name__}: {str(exc)[:300]}")
            raise HTTPException(
                500, "Something went wrong while answering. Please try again."
            ) from None

        latency_ms = elapsed()
        record(question, "refused" if result["refused"] else "answered", latency_ms, result)
        tickers = {c["id"]: c["ticker"] for c in result["chunks"]}
        return {
            "question": question,
            "answer": result["answer"],
            "refused": result["refused"],
            "citations": [
                {**c, "ticker": tickers.get(c["id"], c["id"].split("_")[0])}
                for c in result["citations"]
            ],  # fmt: skip
            "sources": [
                {
                    "id": c["id"],
                    "ticker": c["ticker"],
                    "score": round(c["score"], 4),
                    "source_url": c["source_url"],
                    "snippet": _snippet(c["text"]),
                    "text": c["text"],
                    **(
                        {"rerank_score": round(c["rerank_score"], 4)} if "rerank_score" in c else {}
                    ),
                }
                for c in result["chunks"]
            ],  # fmt: skip
            "latency_ms": latency_ms,
        }

    def topic_map(extra: dict[str, str]):
        nonlocal best_fn
        for name, text in extra.items():
            if not name.strip() or not 3 <= len(text.strip()) <= risk_map.MAX_TOPIC_CHARS:
                raise HTTPException(
                    422,
                    f"Each topic needs a name and a description of 3 to "
                    f"{risk_map.MAX_TOPIC_CHARS} characters.",
                )
        if best_fn is None:
            from src.index import best_per_company  # needs sentence-transformers + psycopg

            best_fn = best_per_company
        topics = {**cfg.get("risk_topics", {}), **{k.strip(): v.strip() for k, v in extra.items()}}
        try:
            return risk_map.cached_build(topics, cfg, best_fn)
        except Exception as exc:
            print(f"WARNING: risk map failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            raise HTTPException(503, "The risk map is unavailable right now. Try again.") from None

    @app.get("/risk-map")
    def get_risk_map():
        return topic_map({})

    @app.post("/risk-map")
    def post_risk_map(req: RiskMapRequest):
        return topic_map(req.topics)

    def changes():
        nonlocal changes_store
        if changes_store is None:
            from src.changes import PgChanges
            from src.index import db_url

            changes_store = PgChanges(db_url())
        return changes_store

    def unavailable(exc: Exception):
        print(f"WARNING: changes failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return HTTPException(503, "Year-over-year changes are unavailable right now. Try again.")

    @app.get("/companies")
    def companies():
        nonlocal overview_fn
        if overview_fn is None:
            from src.index import company_overview  # needs psycopg

            overview_fn = company_overview
        sector_of = {t: s for s, tickers in cfg.get("sectors", {}).items() for t in tickers}
        try:
            indexed = {row[0]: row for row in overview_fn()}
        except Exception as exc:
            print(f"WARNING: company overview failed: {exc}", file=sys.stderr)
            indexed = {}  # the list still shows, without filing details
        return [
            {
                "ticker": t,
                "name": name,
                "sector": sector_of.get(t, ""),
                "filing_date": indexed[t][1] if t in indexed else None,
                "source_url": indexed[t][2] if t in indexed else None,
                "passages": indexed[t][3] if t in indexed else 0,
            }
            for t, name in cfg["companies"].items()
        ]

    @app.get("/changes")
    def changes_summary():
        try:
            summary = changes().summary()
        except Exception as exc:
            raise unavailable(exc) from None
        return {
            "companies": cfg["companies"],
            "sectors": cfg.get("sectors", {}),
            "summary": summary,
        }

    @app.get("/changes/{ticker}")
    def changes_for(ticker: str):
        if ticker not in cfg["companies"]:
            raise HTTPException(404, f"Unknown company: {ticker}.")
        try:
            items = changes().company(ticker)
        except Exception as exc:
            raise unavailable(exc) from None
        return {"ticker": ticker, "company": cfg["companies"][ticker], "items": items}

    @app.get("/stats")
    def stats(days: int = Query(14, ge=1, le=STATS_MAX_DAYS)):
        now = datetime.now(UTC)
        since = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return monitor.summarize(log.rows_since(since), days, now, app_cfg["low_confidence_score"])

    return app


def __getattr__(name):
    """`uvicorn src.api:app` builds the real app on first access (keeps imports light)."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
