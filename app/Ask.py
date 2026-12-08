"""Ask page: question in, cited answer out."""

import altair as alt
import pandas as pd
import streamlit as st
from client import (
    ApiError,
    answer_markdown,
    call,
    highlighted_passage,
    load_config,
    safe_markdown,
    search_settings_sidebar,
    series_color,
    setup_problems,
    start_warmup,
)

from src.highlight import supporting_sentence

MUTED_BAR = "#a3a8b8"  # passages the answer did not cite
MAX_HISTORY = 6  # recent questions kept in the sidebar

# Example chips: short label -> the question it fills in.
EXAMPLES = {
    "Tesla and its suppliers": "What does Tesla say about supply chain risk?",
    "Walmart and cyber attacks": "How could cybersecurity incidents affect Walmart?",
    "Delta and fuel prices": "What risks does Delta Air Lines see from fuel prices?",
    "Pfizer and drug pricing": "How does Pfizer describe risks from drug pricing pressure?",
}

st.set_page_config(page_title="Filings Q&A", page_icon="📄", layout="centered")
start_warmup()  # load the search models while the visitor reads the page
cfg = load_config()
settings = search_settings_sidebar(cfg)
n_companies, n_sectors = len(cfg["companies"]), len(cfg["sectors"])

st.title("Filings Q&A")
st.write(
    f"Ask what {n_companies} large US companies say about the risks they face. Answers come "
    "only from the Risk Factors section of each company's latest annual report (10-K) and "
    "cite the passages they use."
)


@st.cache_data(ttl=300, show_spinner=False)
def setup_check() -> list[str]:
    """Missing secrets, checked at most every five minutes instead of on every click."""
    return setup_problems()


try:
    missing = setup_check()
except ApiError as exc:
    st.warning(str(exc))
    missing = []
if missing:
    st.error(
        f"The app is not fully set up: {' and '.join(f'`{m}`' for m in missing)} missing. "
        "App owner: add them in Streamlit Cloud under Manage app, Settings, Secrets (or as "
        "environment variables), then reboot the app."
    )

st.session_state.setdefault("question", "")
st.session_state.setdefault("history", [])

# A shared link (?q=...) fills in its question and answers it once per visit.
linked = st.query_params.get("q", "").strip()[: cfg["app"]["max_question_chars"]]
answer_link = bool(linked) and st.session_state.get("answered_link") != linked
if answer_link:
    st.session_state.question = linked
    st.session_state.answered_link = linked


def use_example():
    st.session_state.question = EXAMPLES[st.session_state.example]
    st.session_state.example = None  # so the same chip can be chosen again


with st.form("ask", border=False):
    field, button = st.columns([5, 1], vertical_alignment="bottom")
    question = field.text_input(
        "Your question",
        key="question",
        max_chars=cfg["app"]["max_question_chars"],
        placeholder="What does Netflix say about competition?",
    )
    submitted = button.form_submit_button("Ask", type="primary", width="stretch")
st.pills("Try", list(EXAMPLES), key="example", on_change=use_example)
st.caption(
    f"Covers {n_companies} companies in {n_sectors} sectors, from Apple to Visa. Narrow the "
    "search by sector or company in the sidebar. New to 10-K filings? See About the data."
)

if (submitted and question.strip()) or answer_link:
    with st.spinner("Searching the filings and writing a cited answer…"):
        try:
            result = call("POST", "/ask", json={"question": question, "settings": settings})
        except ApiError as exc:
            st.warning(str(exc))
            st.stop()
    # Kept so the answer stays on screen when the visitor uses its controls.
    entry = {"question": question, "result": result, "settings": settings}
    st.session_state.last_answer = entry
    history = [h for h in st.session_state.history if h["question"] != question]
    st.session_state.history = [entry, *history][:MAX_HISTORY]
    st.query_params["q"] = question  # the address now links to this question
    st.session_state.answered_link = question


def reopen(i: int):
    entry = st.session_state.history[i]
    st.session_state.last_answer = entry
    st.session_state.question = entry["question"]
    st.query_params["q"] = entry["question"]
    st.session_state.answered_link = entry["question"]


if st.session_state.history:
    with st.sidebar:
        st.header("Recent questions")
        for i, h in enumerate(st.session_state.history):
            st.button(h["question"], key=f"recent{i}", on_click=reopen, args=(i,), type="tertiary")

last = st.session_state.get("last_answer")
if last:
    result = last["result"]
    sources = result["sources"]
    by_id = {s["id"]: s for s in sources}
    cited = [c for c in result["citations"] if c["id"] in by_id]
    company = {t: n for t, n in cfg["companies"].items()}

    with st.container(border=True):
        st.markdown(f"**{last['question']}**")
        if result["refused"]:
            st.info(
                "Not found in the filings. Risk Factors sections describe risks; they do not "
                "give figures such as revenue, or names such as the CEO's."
            )
        else:
            st.markdown(safe_markdown(result["answer"]))
        meta, download = st.columns([3, 2], vertical_alignment="center")
        meta.caption(
            f"Answered in {result['latency_ms'] / 1000:.1f} s by {cfg['llm']['model']}. "
            "To share it, copy the page address."
        )
        download.download_button(
            "Download answer",
            answer_markdown(last["question"], result, last["settings"], cfg["llm"]["model"]),
            file_name="filings-qa-answer.md",
            mime="text/markdown",
            on_click="ignore",
            icon=":material/download:",
            width="stretch",
        )

    if sources:
        tab_sources, tab_relevance, tab_all = st.tabs(
            [f"Sources ({len(cited)})", "Relevance", f"All passages ({len(sources)})"]
        )
        with tab_sources:
            if not cited:
                st.caption("The answer cites no passage.")
            else:
                st.caption(
                    "The highlighted sentence is the one that best matches what the answer "
                    "says; the whole passage is what it cites."
                )
            for i, c in enumerate(cited):
                passage = by_id[c["id"]]
                text = passage.get("text") or passage["snippet"]
                sentence = supporting_sentence(result["answer"], c["n"], text)
                label = f"[{c['n']}] {company.get(c['ticker'], c['ticker'])} ({c['id']})"
                with st.expander(label, expanded=i == 0):
                    st.markdown(highlighted_passage(text, sentence))
                    st.markdown(f"[Open the 10-K]({c['source_url']})")
        with tab_relevance:
            cited_ids = {c["id"] for c in cited}
            relevance = pd.DataFrame(
                [
                    {
                        "passage": f"{i}. {s['id']}",
                        "similarity": s["score"],
                        "in the answer": "cited" if s["id"] in cited_ids else "not cited",
                        "rerank score": s.get("rerank_score"),
                    }
                    for i, s in enumerate(sources, 1)
                ]
            )
            chart = (
                alt.Chart(relevance)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X(
                        "similarity:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(tickCount=5, format=".1f"),
                        title="similarity to the question",
                    ),
                    y=alt.Y(
                        "passage:N",
                        sort=None,
                        title=None,
                        scale=alt.Scale(paddingInner=0.3),
                        axis=alt.Axis(labelLimit=220, labelOverlap=False),
                    ),
                    color=alt.Color(
                        "in the answer:N",
                        scale=alt.Scale(
                            domain=["cited", "not cited"], range=[series_color(), MUTED_BAR]
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        "passage",
                        "in the answer",
                        alt.Tooltip("similarity:Q", format=".2f"),
                        alt.Tooltip("rerank score:Q", format=".2f"),
                    ],
                )
                .properties(height=32 * len(relevance) + 40)
            )
            st.altair_chart(chart, width="stretch")
            st.caption("In the order the answer received them, after re-ranking if it is on.")
        with tab_all:
            for i, s in enumerate(sources, 1):
                st.markdown(f"**{i}. {s['id']}**, similarity {s['score']:.2f}")
                st.caption(s["snippet"])

st.divider()
st.caption(
    "Questions are logged (text, timing and scores) to monitor the app; see Monitoring. "
    "Not investment advice."
)
