"""Check the live app the way a visitor uses it: open it, ask a question, read the answer.

Run by .github/workflows/live-check.yml (on demand and weekly).
  APP_URL    the app to check (default https://filings.streamlit.app)
  QUESTION   what to ask (default: Tesla supply chain risk); must get a cited answer
  QUESTIONS  optional batch, separated by "|": each must get a cited answer or a clear
             "Not found in the filings." (both are correct behaviour); errors fail the run
Prints what the page shows for each question and a summary table.

A finished answer counts as cited only when the page shows a passage it used. Before the
Ask redesign that was the source line "open the 10-K". Sources now live in a tab, and the
link reads "Open the 10-K" inside the first passage, so the check also accepts a Sources
tab with a positive count together with the citation caption or a named passage.
"Sources (0)" and "The answer cites no passage." are an answer that cited nothing.
"""

from __future__ import annotations

import os
import re
import sys
import time

APP_URL = os.environ.get("APP_URL") or "https://filings.streamlit.app"
QUESTION = os.environ.get("QUESTION") or "What does Tesla say about supply chain risk?"
WAKE_SECONDS = 300  # a sleeping Streamlit Cloud app takes a while to start
# A page load sometimes stalls on a blank page that never recovers, while a fresh load works
# within seconds. Reload when the app has not appeared for this long (or since a wake click).
RELOAD_SECONDS = 60
FAILURE_SCREENSHOT = "app-not-loaded.png"
ANSWER_SECONDS = 300  # a first question after the app wakes can take minutes
WAKE_BUTTON = re.compile(r"get this app back up|wake .*up", re.I)
# What the app shows once it has finished: an answer footer, a refusal, or one of the API's
# error messages (src/api.py, app/client.py). Kept to whole phrases: single words such as
# "limit" also occur in answers and would stop the wait before the answer is complete.
DONE = re.compile(
    r"Answered in|Not found in the filings|Setup incomplete|is not reachable"
    r"|daily limit of questions|Gemini quota is used up|language model is unavailable"
    r"|Something went wrong|Questions are limited to"
)
# The app itself says to retry these. Quota, the daily limit and a missing setup do not
# recover in a minute, so those still fail the run on the first response.
RETRYABLE = re.compile(r"language model is unavailable|Something went wrong|is not reachable")
RETRY_ATTEMPTS = 3
RETRY_SECONDS = 60


def app_frame(page, deadline: float):
    """The frame that renders the app (Streamlit Cloud wraps the app in an iframe).

    Counts as loaded only once the question box is on screen: the sleep page and the
    Streamlit Cloud shell can show the app's name before the app itself is running. The
    wake-up button is searched for in every frame and clicked whenever it appears. A page
    that shows neither for RELOAD_SECONDS is reloaded. On failure the error lists what every
    frame showed and a screenshot is saved for the workflow to upload.
    """
    woke = False
    waiting_since = time.time()
    while time.time() < deadline:
        for frame in page.frames:
            try:
                wake = frame.get_by_role("button", name=WAKE_BUTTON)
                if wake.count():
                    if not woke:
                        print("App was asleep; waking it up", flush=True)
                    woke = True
                    wake.first.click()
                    waiting_since = time.time()
                    break
                if frame.get_by_label("Your question").count():
                    return frame
            except Exception:  # frame navigated away while we looked
                continue
        if time.time() - waiting_since >= RELOAD_SECONDS:
            print(f"App not shown after {RELOAD_SECONDS} s; reloading the page", flush=True)
            try:
                page.reload(wait_until="domcontentloaded", timeout=120_000)
            except Exception as exc:  # a failed reload is retried after the next interval
                print(f"Reload failed: {exc}", flush=True)
            waiting_since = time.time()
            continue
        page.wait_for_timeout(3000)
    try:
        page.screenshot(path=FAILURE_SCREENSHOT, full_page=True)
    except Exception:
        pass
    raise SystemExit(f"The app did not load within {WAKE_SECONDS} s.\n{describe_frames(page)}")


def describe_frames(page) -> str:
    """URL and visible text of every frame: the app itself is inside an iframe."""
    parts = []
    for frame in page.frames:
        try:
            text = " ".join(frame.locator("body").inner_text(timeout=5000).split())
        except Exception as exc:
            text = f"(unreadable: {type(exc).__name__})"
        parts.append(f"- {frame.url}: {text[:500] or '(blank)'}")
    return "\n".join(parts) or "- (no frames)"


# "Sources (3)" is the tab the redesign renders from the number of citations. The caption
# and the "[2] Pfizer (PFE_1A_0002)" label are written only for a passage the answer cited.
_SOURCE_COUNT = re.compile(r"Sources \(([1-9]\d*)\)")
_PASSAGE_LABEL = re.compile(r"\[\d+\] .+ \([A-Z]+_[A-Za-z0-9_]+\)")
_FILING_LINK = re.compile(r"open the 10-k", re.IGNORECASE)
_CITE_CAPTION = "the whole passage is what it cites"
_UNCITED = "The answer cites no passage."


def has_citation(shown: str) -> bool:
    """True when the visible page shows a passage the answer cites."""
    if _SOURCE_COUNT.search(shown) and (
        _CITE_CAPTION in shown or _FILING_LINK.search(shown) or _PASSAGE_LABEL.search(shown)
    ):
        return True
    # The pre-redesign source list was a line ending in "open the 10-K", with no Sources tab.
    if _UNCITED in shown or re.search(r"Sources \(0\)", shown):
        return False
    return _FILING_LINK.search(shown) is not None


def classify(shown: str) -> str:
    """What the page shows: a cited answer, a refusal, or anything else (a failure)."""
    if "Answered in" in shown and has_citation(shown):
        return "answered"
    if "Not found in the filings" in shown:
        return "not found"
    return "problem"


def _page_text(frame) -> str:
    try:
        return frame.locator("body").inner_text().split("Your question", 1)[-1]
    except Exception:  # the frame navigated while the answer was rendering
        return ""


def ask_once(page, question: str) -> tuple[str, str]:
    """Ask one question in a fresh session; return (outcome, text the app shows)."""
    page.goto(APP_URL, wait_until="domcontentloaded", timeout=120_000)
    frame = app_frame(page, time.time() + WAKE_SECONDS)
    frame.get_by_label("Your question").fill(question)
    frame.get_by_role("button", name="Ask", exact=True).click()
    deadline = time.time() + ANSWER_SECONDS
    shown = ""
    while time.time() < deadline:
        shown = _page_text(frame) or shown
        if "Answered in" in shown or DONE.search(shown):
            break
        page.wait_for_timeout(2000)
    page.wait_for_timeout(1000)
    shown = _page_text(frame) or shown
    return classify(shown), shown.strip()


def ask(page, question: str) -> tuple[str, str]:
    """Ask, retrying a short model or network blip the app tells the visitor to retry."""
    outcome, shown = "problem", ""
    for attempt in range(RETRY_ATTEMPTS):
        outcome, shown = ask_once(page, question)
        if outcome != "problem" or attempt == RETRY_ATTEMPTS - 1 or not RETRYABLE.search(shown):
            return outcome, shown
        print(
            f"Transient error; retrying in {RETRY_SECONDS} s ({attempt + 1}/{RETRY_ATTEMPTS})",
            flush=True,
        )
        page.wait_for_timeout(RETRY_SECONDS * 1000)
    return outcome, shown


def main() -> None:
    from playwright.sync_api import sync_playwright

    batch = [q.strip() for q in os.environ.get("QUESTIONS", "").split("|") if q.strip()]
    questions = batch or [QUESTION]
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        page = browser.new_page(viewport={"width": 1280, "height": 1100})
        for question in questions:
            outcome, shown = ask(page, question)
            results.append((question, outcome))
            print(f"---- {question} -> {outcome} ----\n{shown[:2500]}\n", flush=True)
        page.screenshot(path="live-check.png", full_page=True)
        browser.close()

    print("| outcome | question |\n|---|---|")
    for question, outcome in results:
        print(f"| {outcome} | {question} |")
    allowed = {"answered", "not found"} if batch else {"answered"}
    failed = [q for q, outcome in results if outcome not in allowed]
    if failed:
        sys.exit(f"{len(failed)} question(s) did not get the expected response: {failed}")
    print(f"Live app handled all {len(results)} question(s).")


if __name__ == "__main__":
    main()
