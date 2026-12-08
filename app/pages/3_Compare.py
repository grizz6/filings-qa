"""Compare: one question, answered from each chosen company's filing, side by side."""

import altair as alt
import pandas as pd
import streamlit as st
from client import (
    ApiError,
    call,
    load_config,
    safe_markdown,
    search_settings_sidebar,
    series_color,
)

MIN_COMPANIES, MAX_COMPANIES = 2, 4
# Example chips: label -> (question, companies).
EXAMPLES = {
    "Supply chains: Tesla, Nike, Walmart": (
        "How do they describe supply chain risk?",
        ["TSLA", "NKE", "WMT"],
    ),
    "Cyber attacks: JPMorgan, Microsoft, Netflix": (
        "How could cybersecurity incidents affect them?",
        ["JPM", "MSFT", "NFLX"],
    ),
    "Climate: Exxon, Delta, Pfizer": (
        "What do they say about climate change?",
        ["XOM", "DAL", "PFE"],
    ),
}

st.set_page_config(page_title="Compare | Filings Q&A", page_icon="⚖️", layout="wide")
cfg = load_config()
names = cfg["companies"]
sector_of = {t: sector for sector, tickers in cfg["sectors"].items() for t in tickers}
settings = search_settings_sidebar(cfg, choose_companies=False)

st.title("Compare companies")
st.write(
    "Ask one question and read each company's answer side by side. Every answer comes only "
    "from that company's own 10-K and cites it."
)

st.session_state.setdefault("compare_question", "")
st.session_state.setdefault("compare_companies", ["TSLA", "NKE"])


def use_example():
    question, tickers = EXAMPLES[st.session_state.compare_example]
    st.session_state.compare_question = question
    st.session_state.compare_companies = tickers
    st.session_state.compare_example = None  # so the same chip can be chosen again


with st.form("compare", border=False):
    question = st.text_input(
        "Question",
        key="compare_question",
        max_chars=cfg["app"]["max_question_chars"],
        placeholder="How do they describe supply chain risk?",
        help="Leave out company names: the question is put to each company you pick.",
    )
    pick, button = st.columns([5, 1], vertical_alignment="bottom")
    chosen = pick.multiselect(
        f"Companies ({MIN_COMPANIES} to {MAX_COMPANIES})",
        list(names),
        key="compare_companies",
        format_func=lambda t: f"{names[t]} ({t}), {sector_of[t]}",
        max_selections=MAX_COMPANIES,
    )
    submitted = button.form_submit_button("Compare", type="primary", width="stretch")
st.pills("Try", list(EXAMPLES), key="compare_example", on_change=use_example)
st.caption("Each company counts as one question toward the app's daily limit.")

if submitted:
    if not question.strip():
        st.warning("Write a question first.")
        st.stop()
    if len(chosen) < MIN_COMPANIES:
        st.warning(f"Pick at least {MIN_COMPANIES} companies.")
        st.stop()
    results = {}
    progress = st.progress(0.0, text="Asking each filing…")
    for i, ticker in enumerate(chosen):
        progress.progress(i / len(chosen), text=f"Reading {names[ticker]}'s filing…")
        try:
            results[ticker] = call(
                "POST",
                "/ask",
                json={"question": question, "settings": {**settings, "companies": [ticker]}},
            )
        except ApiError as exc:
            results[ticker] = {"error": str(exc)}
    progress.empty()
    st.session_state.compare_results = {"question": question, "answers": results}

done = st.session_state.get("compare_results")
if not done:
    st.stop()

st.subheader(done["question"])
answers = done["answers"]
for col, (ticker, result) in zip(st.columns(len(answers)), answers.items(), strict=True):
    with col, st.container(border=True):
        st.markdown(f"**{names[ticker]}**")
        if "error" in result:
            st.warning(result["error"])
            continue
        if result["refused"]:
            st.info("Not found in this filing.")
        else:
            st.markdown(safe_markdown(result["answer"]))
            links = ", ".join(
                f'[{c["n"]}]({c["source_url"]} "{c["id"]}")' for c in result["citations"]
            )
            if links:
                st.caption(f"Sources in the 10-K: {links}")
        st.caption(f"Answered in {result['latency_ms'] / 1000:.1f} s")

fit = pd.DataFrame(
    [
        {"company": f"{names[t]} ({t})", "similarity": max(s["score"] for s in r["sources"])}
        for t, r in answers.items()
        if r.get("sources")
    ]
)
if not fit.empty:
    st.markdown("**How directly each filing addresses the question**")
    st.caption("The similarity of each company's best-matching passage to the question.")
    chart = (
        alt.Chart(fit)
        .mark_bar(color=series_color(), cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "similarity:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(tickCount=5, format=".1f"),
                title="best passage similarity",
            ),
            y=alt.Y(
                "company:N",
                sort="-x",
                title=None,
                scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelLimit=220, labelOverlap=False),
            ),
            tooltip=["company", alt.Tooltip("similarity:Q", format=".2f")],
        )
        .properties(height=44 * len(fit) + 70)
    )
    st.altair_chart(chart, width="stretch")
