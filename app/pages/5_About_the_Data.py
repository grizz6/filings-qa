"""About the data: what the app reads, how it answers, how to read its scores, and its limits."""

import pandas as pd
import streamlit as st
from client import ApiError, call, load_config

st.set_page_config(page_title="About the data | Filings Q&A", page_icon="📚", layout="centered")
cfg = load_config()
retrieval, low_score = cfg["retrieval"], cfg["app"]["low_confidence_score"]

st.title("About the data")

st.subheader("What the app reads")
st.write(
    "Every US public company files an annual report with the Securities and Exchange "
    "Commission, called a Form 10-K. Its Risk Factors section (Item 1A) is where the company "
    "lists what could hurt its business: competition, regulation, cyber attacks, supply "
    "problems, lawsuits and more. Securities law requires it to cover the material risks, so "
    "it is a frank, if long, account of what management worries about."
)
st.write(
    f"This app reads the Risk Factors section of the latest 10-K of {len(cfg['companies'])} "
    f"large companies in {len(cfg['sectors'])} sectors, downloaded directly from the SEC's "
    "EDGAR system. The What changed page also reads each company's previous 10-K."
)


@st.cache_data(ttl=3600, show_spinner=False)
def load_companies() -> list[dict]:
    return call("GET", "/companies")


try:
    companies = pd.DataFrame(load_companies())
except ApiError as exc:
    st.warning(str(exc))
    companies = pd.DataFrame()
if not companies.empty:
    st.dataframe(
        companies[["sector", "name", "ticker", "filing_date", "source_url", "passages"]],
        hide_index=True,
        width="stretch",
        column_config={
            "sector": "Sector",
            "name": "Company",
            "ticker": "Ticker",
            "filing_date": st.column_config.TextColumn("Latest 10-K filed"),
            "source_url": st.column_config.LinkColumn("10-K", display_text="Open"),
            "passages": st.column_config.NumberColumn("Passages", help="Searchable pieces"),
        },
    )

st.subheader("How an answer is made")
st.markdown(
    f"""
1. Each Risk Factors section is cut into passages of about
   {cfg["chunking"]["size_words"]} words, and each passage is turned into numbers that
   capture its meaning (an embedding).
2. Your question is turned into numbers the same way. If it names a company, only that
   company's filing is searched.
3. The {retrieval["rerank_candidates"]} closest passages are re-checked by a second model
   that reads the question and passage together, and the best {retrieval["top_k"]} are kept.
4. A language model writes the answer from those passages only, citing each one it uses. If
   they do not answer the question, it says "Not found in the filings."
"""
)

st.subheader("How to read the scores")
st.write(
    "Scores on the Ask, Risk Explorer and Compare pages are similarities between 0 and 1: how "
    "close a passage's meaning is to the question or topic."
)
st.markdown(
    f"""
- **0.55 and above:** the passage is squarely about it. Answerable questions usually find
  passages in this range.
- **{low_score:.2f} to 0.55:** related; read the passage to judge.
- **Below {low_score:.2f}:** a weak match. Questions the filings cannot answer usually score
  about 0.30 to 0.35, and the Monitoring page counts these as weak matches.
"""
)
st.write(
    "Scores compare passages with each other; they do not rate how serious a risk is. A "
    "company that discusses a topic at length may score lower than one with a single, "
    "precisely worded paragraph."
)

st.subheader("Limits")
st.markdown(
    """
- Only the Risk Factors section is read, not the financial statements or management's
  discussion, so the app cannot give figures such as revenue or profit.
- Each answer reflects the latest 10-K, which can be up to a year old.
- Answers are written by a language model. Check the cited passages before relying on one.
- This is a research aid, not investment advice.
"""
)
