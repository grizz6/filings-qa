from src.config import load_config


def test_every_company_is_in_exactly_one_sector():
    cfg = load_config()
    assert len(cfg["companies"]) == 30
    listed = [t for tickers in cfg["sectors"].values() for t in tickers]
    assert sorted(listed) == sorted(cfg["companies"])  # each once, none unknown


def test_aliases_and_short_name_exceptions_name_real_companies():
    cfg = load_config()
    assert set(cfg["aliases"]) <= set(cfg["companies"])
    assert set(cfg["no_short_name"]) <= set(cfg["companies"])


def test_chunk_overlap_smaller_than_chunk():
    chunking = load_config()["chunking"]
    assert 0 <= chunking["overlap_words"] < chunking["size_words"]


def test_llm_settings_present():
    llm = load_config()["llm"]
    assert llm["provider"] == "gemini"
    assert llm["endpoint"].startswith("https://")
    assert llm["model"]
