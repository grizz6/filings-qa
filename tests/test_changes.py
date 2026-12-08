import json

from src import changes

KEPT = "The Company depends on a small number of suppliers for key components used in its products."
REWORDED_OLD = ("Changes in tariffs and trade policy could increase our costs and reduce demand "
                "for our products in several of the markets where we operate.")  # fmt: skip
REWORDED_NEW = ("Changes in tariffs and trade policy could increase our costs, disrupt supply "
                "and reduce demand for our products in several of the markets where we "
                "operate.")  # fmt: skip
GONE = "Pandemic shutdowns may again close our stores and offices for extended periods of time."
FRESH = "Rules on artificial intelligence are evolving quickly and may limit how we use new models."
PREVIOUS = "\n".join(["Supply", KEPT, REWORDED_OLD, GONE])
LATEST = "\n".join(["Supply", KEPT, REWORDED_NEW, FRESH])


def test_paragraphs_skip_headings_and_fragments():
    assert changes.paragraphs("Risk Factors\n" + KEPT + "\nshort line") == [KEPT]


def test_compare_labels_each_paragraph():
    rows = changes.compare(LATEST, PREVIOUS)
    kinds = {r["kind"]: r for r in rows}
    assert [r["kind"] for r in rows] == ["unchanged", "reworded", "new", "removed"]
    assert kinds["reworded"]["previous_text"] == REWORDED_OLD
    assert changes.REWORD_RATIO <= kinds["reworded"]["similarity"] < changes.SAME_RATIO
    assert kinds["new"]["text"] == FRESH and kinds["removed"]["previous_text"] == GONE


def test_summarize_counts_and_share_changed():
    s = changes.summarize(changes.compare(LATEST, PREVIOUS))
    assert s == {"new": 1, "removed": 1, "reworded": 1, "unchanged": 1, "share_changed": 0.667}


def test_word_diff_marks_inserted_and_deleted_words():
    diff = changes.word_diff("costs and reduce demand", "costs, disrupt supply and reduce demand")
    assert diff == [("-", "costs"), ("+", "costs, disrupt supply"), ("=", "and reduce demand")]


def test_compare_all_uses_both_manifests_and_skips_missing(tmp_path):
    for folder, text in (("new", LATEST), ("old", PREVIOUS)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "TSLA.txt").write_text(text)
    filing = {"ticker": "TSLA", "filing_date": "2026-01-29", "url": "https://sec/new"}
    old = {"ticker": "TSLA", "filing_date": "2025-01-30", "url": "https://sec/old"}
    (tmp_path / "m.json").write_text(json.dumps([filing, {**filing, "ticker": "NKE"}]))
    (tmp_path / "p.json").write_text(json.dumps([old]))
    rows = changes.compare_all(tmp_path / "new", tmp_path / "old", tmp_path / "m.json",
                               tmp_path / "p.json")  # fmt: skip
    assert {r["ticker"] for r in rows} == {"TSLA"}  # NKE has no previous filing
    assert rows[0]["previous_filing_date"] == "2025-01-30"
    assert rows[0]["source_url"] == "https://sec/new"


def test_write_replaces_one_index_in_a_transaction():
    calls = []

    class Cur:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            calls.append((sql, params))

        def executemany(self, sql, rows):
            calls.append((sql, rows))

    class Conn:
        committed = False

        def cursor(self):
            return Cur()

        def commit(self):
            Conn.committed = True

    rows = [{c: f"v_{c}" for c in changes.COLUMNS}]
    changes.write(Conn(), rows, "ci")
    sqls = [sql for sql, _ in calls]
    assert any("ENABLE ROW LEVEL SECURITY" in s for s in sqls)
    assert ("DELETE FROM risk_changes WHERE index_name = %s", ("ci",)) in calls
    insert_sql, params = calls[-1]
    assert insert_sql.count("%s") == len(params[0]) == len(changes.COLUMNS) + 1
    assert params[0][0] == "ci" and Conn.committed


def test_summary_from_counts_orders_by_share_changed():
    base = {"filing_date": "2026", "previous_filing_date": "2025"}
    rows = [{"ticker": "A", "kind": "unchanged", "n": 9, **base},
            {"ticker": "A", "kind": "new", "n": 1, **base},
            {"ticker": "B", "kind": "reworded", "n": 5, **base},
            {"ticker": "B", "kind": "unchanged", "n": 5, **base}]  # fmt: skip
    out = changes.summary_from_counts(rows)
    assert [(e["ticker"], e["share_changed"]) for e in out] == [("B", 0.5), ("A", 0.1)]
    assert out[1]["removed"] == 0
