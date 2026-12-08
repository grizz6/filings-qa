"""What changed in each company's Risk Factors between its previous and latest 10-K.

Both sections are split into paragraphs (lines of at least MIN_WORDS words; shorter lines
are headings and fragments). Each latest paragraph is matched with its most similar previous
paragraph: word-set overlap shortlists candidates, then difflib measures how much of the
wording they share.

- unchanged: SAME_RATIO or more of the wording is shared;
- reworded: between REWORD_RATIO and SAME_RATIO (the same risk, described differently);
- new: below REWORD_RATIO against every previous paragraph;
- removed: a previous paragraph that no latest paragraph matches at REWORD_RATIO.

No language model is involved, so the comparison is deterministic and free to rebuild.
Results are stored in the risk_changes table, by index_name like the chunks.

Run:  python -m src.changes --index-name main   (needs data/sections and data/sections_prev)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from src.config import ROOT

SECTIONS_DIR = ROOT / "data" / "sections"
SECTIONS_PREV_DIR = ROOT / "data" / "sections_prev"
MANIFEST = ROOT / "data" / "raw" / "manifest.json"
MANIFEST_PREV = ROOT / "data" / "raw_prev" / "manifest.json"

MIN_WORDS = 12
SAME_RATIO = 0.95
REWORD_RATIO = 0.55
SHORTLIST = 4  # candidates compared in full for each paragraph
KINDS = ("new", "removed", "reworded", "unchanged")

SCHEMA_SQL = [
    """CREATE TABLE IF NOT EXISTS risk_changes (
        index_name           text    NOT NULL,
        ticker               text    NOT NULL,
        kind                 text    NOT NULL,
        position             integer NOT NULL,
        text                 text    NOT NULL,
        previous_text        text    NOT NULL,
        similarity           real    NOT NULL,
        filing_date          text    NOT NULL,
        previous_filing_date text    NOT NULL,
        source_url           text    NOT NULL,
        previous_source_url  text    NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS risk_changes_ticker ON risk_changes (index_name, ticker)",
    # Closes the Supabase Data API path; the app connects as the owner, which RLS does not limit.
    "ALTER TABLE risk_changes ENABLE ROW LEVEL SECURITY",
]
COLUMNS = ("ticker", "kind", "position", "text", "previous_text", "similarity", "filing_date",
           "previous_filing_date", "source_url", "previous_source_url")  # fmt: skip


def paragraphs(section: str) -> list[str]:
    return [
        " ".join(line.split()) for line in section.splitlines() if len(line.split()) >= MIN_WORDS
    ]


def _words(text: str) -> list[str]:
    return text.lower().split()


def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, _words(a), _words(b), autojunk=False).ratio()


def _best_match(text: str, others: list[str], other_sets: list[set[str]]) -> tuple[int, float]:
    """Index and similarity of the most similar paragraph in others (-1, 0.0 if none)."""
    words = set(_words(text))
    overlap = [len(words & s) / (len(words | s) or 1) for s in other_sets]
    shortlist = sorted(range(len(others)), key=lambda i: -overlap[i])[:SHORTLIST]
    best, best_ratio = -1, 0.0
    for i in shortlist:
        if overlap[i] == 0:
            continue
        r = ratio(text, others[i])
        if r > best_ratio:
            best, best_ratio = i, r
    return best, best_ratio


def compare(latest: str, previous: str) -> list[dict]:
    """One row per latest paragraph (new, reworded, unchanged) and per removed paragraph."""
    new_paras, old_paras = paragraphs(latest), paragraphs(previous)
    old_sets = [set(_words(p)) for p in old_paras]
    new_sets = [set(_words(p)) for p in new_paras]
    rows = []
    for pos, text in enumerate(new_paras):
        i, r = _best_match(text, old_paras, old_sets)
        kind = "unchanged" if r >= SAME_RATIO else "reworded" if r >= REWORD_RATIO else "new"
        previous_text = old_paras[i] if kind == "reworded" else ""
        rows.append({"kind": kind, "position": pos, "text": text,
                     "previous_text": previous_text, "similarity": round(r, 3)})  # fmt: skip
    for pos, text in enumerate(old_paras):
        _, r = _best_match(text, new_paras, new_sets)
        if r < REWORD_RATIO:
            rows.append({"kind": "removed", "position": pos, "text": "",
                         "previous_text": text, "similarity": round(r, 3)})  # fmt: skip
    return rows


def summarize(rows: list[dict]) -> dict:
    """Counts by kind, and the share of latest paragraphs that are new or reworded."""
    counts = Counter(r["kind"] for r in rows)
    latest = counts["new"] + counts["reworded"] + counts["unchanged"]
    out = {k: counts[k] for k in KINDS}
    out["share_changed"] = (
        round((counts["new"] + counts["reworded"]) / latest, 3) if latest else 0.0
    )
    return out


def word_diff(old: str, new: str) -> list[tuple[str, str]]:
    """The wording change from old to new as (op, text) pieces: op is =, + or -."""
    a, b = old.split(), new.split()
    pieces = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            pieces.append(("=", " ".join(a[i1:i2])))
            continue
        if i2 > i1:
            pieces.append(("-", " ".join(a[i1:i2])))
        if j2 > j1:
            pieces.append(("+", " ".join(b[j1:j2])))
    return pieces


def compare_all(
    sections_dir: Path = SECTIONS_DIR,
    prev_dir: Path = SECTIONS_PREV_DIR,
    manifest: Path = MANIFEST,
    manifest_prev: Path = MANIFEST_PREV,
) -> list[dict]:
    """Rows for every company with both sections, ready for write()."""
    latest = {f["ticker"]: f for f in json.loads(Path(manifest).read_text())}
    previous = {f["ticker"]: f for f in json.loads(Path(manifest_prev).read_text())}
    rows = []
    for ticker, filing in latest.items():
        old = previous.get(ticker)
        new_file, old_file = Path(sections_dir) / f"{ticker}.txt", Path(prev_dir) / f"{ticker}.txt"
        if old is None or not new_file.exists() or not old_file.exists():
            continue
        for r in compare(new_file.read_text(), old_file.read_text()):
            rows.append({**r, "ticker": ticker, "filing_date": filing["filing_date"],
                         "previous_filing_date": old["filing_date"], "source_url": filing["url"],
                         "previous_source_url": old["url"]})  # fmt: skip
    return rows


def write(conn, rows: list[dict], index_name: str) -> None:
    """Replace all rows of index_name in one transaction."""
    cols = ", ".join(COLUMNS)
    marks = ", ".join(["%s"] * (len(COLUMNS) + 1))
    with conn.cursor() as cur:
        for stmt in SCHEMA_SQL:
            cur.execute(stmt)
        cur.execute("DELETE FROM risk_changes WHERE index_name = %s", (index_name,))
        cur.executemany(
            f"INSERT INTO risk_changes (index_name, {cols}) VALUES ({marks})",
            [(index_name, *(r[c] for c in COLUMNS)) for r in rows],
        )
    conn.commit()


class PgChanges:
    """Reads stored comparisons for the API (one short connection per call)."""

    def __init__(self, url: str, index_name: str = "main"):
        self.url, self.index_name = url, index_name

    def _rows(self, sql: str, params: tuple) -> list[dict]:
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(self.url, row_factory=dict_row) as conn:
            return conn.execute(sql, params).fetchall()

    def summary(self) -> list[dict]:
        rows = self._rows(
            "SELECT ticker, kind, count(*) AS n, max(filing_date) AS filing_date, "
            "max(previous_filing_date) AS previous_filing_date FROM risk_changes "
            "WHERE index_name = %s GROUP BY ticker, kind",
            (self.index_name,),
        )
        return summary_from_counts(rows)

    def company(self, ticker: str) -> list[dict]:
        return self._rows(
            "SELECT kind, position, text, previous_text, similarity, filing_date, "
            "previous_filing_date, source_url, previous_source_url FROM risk_changes "
            "WHERE index_name = %s AND ticker = %s AND kind <> 'unchanged' "
            "ORDER BY kind, position",
            (self.index_name, ticker),
        )


def summary_from_counts(rows: list[dict]) -> list[dict]:
    """Per-company summary from (ticker, kind, n, filing dates) rows."""
    by_ticker: dict[str, dict] = {}
    for r in rows:
        entry = by_ticker.setdefault(
            r["ticker"],
            {"ticker": r["ticker"], **dict.fromkeys(KINDS, 0),
             "filing_date": r["filing_date"], "previous_filing_date": r["previous_filing_date"]},
        )  # fmt: skip
        entry[r["kind"]] = r["n"]
    out = []
    for entry in by_ticker.values():
        latest = entry["new"] + entry["reworded"] + entry["unchanged"]
        share = (entry["new"] + entry["reworded"]) / latest if latest else 0.0
        out.append({**entry, "share_changed": round(share, 3)})
    return sorted(out, key=lambda e: -e["share_changed"])


def main() -> None:
    from src.index import connect, db_url

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--index-name", default="main")
    args = p.parse_args()
    rows = compare_all()
    if not rows:
        sys.exit("No company has both a latest and a previous Risk Factors section.")
    conn = connect(db_url())
    try:
        write(conn, rows, args.index_name)
    finally:
        conn.close()
    by_ticker: dict[str, list[dict]] = {}
    for r in rows:
        by_ticker.setdefault(r["ticker"], []).append(r)
    print(f"{'':5} {'new':>4} {'removed':>8} {'reworded':>9} {'unchanged':>10} {'changed':>8}")
    for ticker, company_rows in by_ticker.items():
        s = summarize(company_rows)
        print(f"{ticker:5} {s['new']:4} {s['removed']:8} {s['reworded']:9} {s['unchanged']:10} "
              f"{s['share_changed']:8.0%}")  # fmt: skip
    print(
        f"Stored {len(rows)} rows for {len(by_ticker)} companies (index_name={args.index_name!r})"
    )


if __name__ == "__main__":
    main()
