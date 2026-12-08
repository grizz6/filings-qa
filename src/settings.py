"""Per-question search settings a visitor can choose (the Ask page sidebar).

- companies: search only these filings, instead of the companies named in the question;
- sectors: search only companies in these sectors (a company the question names still
  counts if it is in one of them);
- passages: how many passages the answer may use (top_k);
- rerank: re-order the passages with the cross-encoder (only if config.yaml names one);
- detail: "short" (2 to 5 sentences) or "detailed" (5 to 10 sentences).

Anything left out falls back to config.yaml.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_PASSAGES = 12
Detail = Literal["short", "detailed"]


class SearchSettings(BaseModel):
    companies: list[str] | None = Field(default=None, max_length=50)
    sectors: list[str] | None = Field(default=None, max_length=20)
    passages: int | None = Field(default=None, ge=1, le=MAX_PASSAGES)
    rerank: bool | None = None
    detail: Detail = "short"


def unknown_companies(settings: SearchSettings, cfg: dict) -> list[str]:
    return [t for t in settings.companies or [] if t not in cfg["companies"]]


def unknown_sectors(settings: SearchSettings, cfg: dict) -> list[str]:
    return [s for s in settings.sectors or [] if s not in cfg.get("sectors", {})]


def companies_to_search(settings: SearchSettings, question: str, cfg: dict) -> list[str] | None:
    """The filings to search: chosen companies, else the chosen sectors' companies (narrowed
    to those the question names, if any), else None (the question decides)."""
    if settings.companies:
        return settings.companies
    if not settings.sectors:
        return None
    from src.retrieve import detect_companies

    allowed = [t for s in settings.sectors for t in cfg["sectors"][s]]
    named = [t for t in detect_companies(question, cfg) if t in allowed]
    return named or allowed


def apply(settings: SearchSettings, cfg: dict) -> dict:
    """cfg with the settings' retrieval choices applied (the shared cfg is not changed)."""
    retrieval = dict(cfg["retrieval"])
    if settings.passages:
        retrieval["top_k"] = settings.passages
    if settings.rerank is False:
        retrieval["rerank_model"] = None
    return {**cfg, "retrieval": retrieval}
