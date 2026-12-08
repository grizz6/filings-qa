"""What changed: each company's Risk Factors compared with its previous 10-K."""

import altair as alt
import pandas as pd
import streamlit as st
from client import ApiError, call, escape_markdown, series_color

from src.changes import word_diff

SHOW_FIRST = 20  # paragraphs per tab before "Show all"
LIGHT_BAR = "#86b6ef"  # reworded, next to the darker blue for new

st.set_page_config(page_title="What changed | Filings Q&A", page_icon="🔁", layout="wide")

st.title("What changed this year")
st.write(
    "Companies revise their Risk Factors every year. This page compares each company's latest "
    "10-K with the one before it, paragraph by paragraph: what is new, what was removed and "
    "what was reworded. Nothing here is written by AI."
)


@st.cache_data(ttl=3600, show_spinner=False)
def load_summary() -> dict:
    return call("GET", "/changes")


@st.cache_data(ttl=3600, show_spinner=False)
def load_company(ticker: str) -> dict:
    return call("GET", f"/changes/{ticker}")


try:
    data = load_summary()
except ApiError as exc:
    st.warning(str(exc))
    st.stop()

names, sectors = data["companies"], data["sectors"]
summary = pd.DataFrame(data["summary"])
if summary.empty:
    st.info("No comparisons yet. They are built with the filings, the next time the data updates.")
    st.stop()
summary["company"] = summary["ticker"].map(
    lambda t: t if names.get(t, t) == t else f"{names[t]} ({t})"
)

chosen_sectors = st.columns([2, 3])[0].multiselect(
    "Sectors", list(sectors), placeholder="All sectors"
)
if chosen_sectors:
    keep = {t for s in chosen_sectors for t in sectors[s]}
    summary = summary[summary["ticker"].isin(keep)]

total = summary["new"] + summary["reworded"] + summary["unchanged"]
shares = pd.concat(
    [
        pd.DataFrame({"company": summary["company"], "kind": kind, "share": summary[kind] / total})
        for kind in ("new", "reworded")
    ]
)
order = summary.sort_values("share_changed", ascending=False)["company"].tolist()
st.markdown("**Share of this year's paragraphs that are new or reworded**")
chart = (
    alt.Chart(shares)
    .mark_bar(cornerRadiusEnd=3)
    .encode(
        x=alt.X(
            "share:Q",
            stack="zero",
            title=None,
            axis=alt.Axis(format="%", tickCount=5),
            scale=alt.Scale(domain=[0, 1]),
        ),
        y=alt.Y(
            "company:N",
            sort=order,
            title=None,
            scale=alt.Scale(paddingInner=0.25),
            axis=alt.Axis(labelLimit=220, labelOverlap=False),
        ),
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(domain=["new", "reworded"], range=[series_color(), LIGHT_BAR]),
            legend=alt.Legend(orient="top", title=None),
        ),
        order=alt.Order("kind:N", sort="ascending"),
        tooltip=["company", "kind", alt.Tooltip("share:Q", format=".0%")],
    )
    .properties(height=24 * len(order) + 50)
)
st.altair_chart(chart, width="stretch")
st.caption(
    "A very high share usually means the company reorganized or rewrote its section, not that "
    "all of its risks are new."
)

st.subheader("One company up close")
# ?company=TSLA opens that company; choosing one puts it in the address to share.
label_of = dict(zip(summary["ticker"], summary["company"], strict=True))
linked = label_of.get(st.query_params.get("company", ""))
pick = st.selectbox("Company", order, index=order.index(linked) if linked in order else 0)
row = summary[summary["company"] == pick].iloc[0]
ticker = row["ticker"]
st.query_params["company"] = ticker

k = st.columns(4)
k[0].metric("New paragraphs", int(row["new"]), border=True)
k[1].metric("Removed", int(row["removed"]), border=True)
k[2].metric("Reworded", int(row["reworded"]), border=True)
k[3].metric("Unchanged", int(row["unchanged"]), border=True)
st.caption(
    f"Latest 10-K filed {row['filing_date']}, compared with the one filed "
    f"{row['previous_filing_date']}."
)

try:
    items = pd.DataFrame(load_company(ticker)["items"])
except ApiError as exc:
    st.warning(str(exc))
    st.stop()


def by_kind(kind: str) -> list[dict]:
    if items.empty:
        return []
    return items[items["kind"] == kind].sort_values("position").to_dict("records")


def diff_markdown(old: str, new: str) -> str:
    """Reworded paragraph: added words in green, removed words struck through in red."""
    parts = []
    for op, text in word_diff(old, new):
        text = escape_markdown(text)
        parts.append(text if op == "=" else f":green[{text}]" if op == "+" else f":red[~~{text}~~]")
    return " ".join(parts)


def show(rows: list[dict], render, key: str) -> None:
    if not rows:
        st.caption("None.")
        return
    show_all = len(rows) > SHOW_FIRST and st.toggle(f"Show all {len(rows)}", key=key)
    for r in rows if show_all else rows[:SHOW_FIRST]:
        with st.container(border=True):
            render(r)


new, removed, reworded = by_kind("new"), by_kind("removed"), by_kind("reworded")
tabs = st.tabs([f"New ({len(new)})", f"Removed ({len(removed)})", f"Reworded ({len(reworded)})"])
with tabs[0]:
    show(new, lambda r: st.markdown(escape_markdown(r["text"])), "all_new")
with tabs[1]:
    show(removed, lambda r: st.markdown(escape_markdown(r["previous_text"])), "all_removed")
with tabs[2]:
    st.caption("Added words in green; removed words struck through in red.")
    show(reworded, lambda r: st.markdown(diff_markdown(r["previous_text"], r["text"])), "all_rew")
