import pytest

from checks import live_check

ANSWER = (
    "While Nike uses hedging activities to reduce volatility, these measures also limit the "
    "potential positive impact of a weaker U.S. Dollar [2]. Quota rules may apply [1]."
)


def test_answer_text_does_not_end_the_wait_early():
    # An answer that is still rendering (no footer yet) must not count as finished, even
    # when it mentions words like "limit" or "quota".
    assert not live_check.DONE.search(ANSWER)
    assert live_check.DONE.search(ANSWER + "\nAnswered in 16.6 s · model m")


@pytest.mark.parametrize(
    "message",
    [
        "Not found in the filings.",
        "The demo's daily limit of questions is reached. Try again tomorrow (UTC).",
        "The free Gemini quota is used up for today. Try again tomorrow.",
        "The language model is unavailable right now. Try again in a minute.",
        "Something went wrong while answering. Please try again.",
        "Questions are limited to 500 characters.",
        "The API is not reachable. It may still be starting; retry in a minute.",
        "Setup incomplete: missing `GEMINI_API_KEY`.",
    ],
)
def test_every_final_app_message_ends_the_wait(message):
    assert live_check.DONE.search(message)


# Shapes taken from the pages the December 7 checks actually read.
CITED_REDESIGN = """
What risks does Pfizer see from patent expirations?
Pfizer anticipates a revenue reduction as products lose exclusivity [2][4].
Answered in 7.4 s by gemini-3.1-flash-lite
Download answer
Sources (3)
Relevance
All passages (8)
The highlighted sentence is the one that best matches what the answer says;
the whole passage is what it cites.
[2] Pfizer (PFE_1A_0002)
impact of competitive product launches
"""

CITED_OLD_LAYOUT = """
Component shortages could delay production [1].
Sources
[1] TSLA · TSLA_1A_0002 · open the 10-K
Answered in 2.3 s · model m
"""

UNCITED = """
The filing says to open the 10-K for details, but this answer never cites one.
Answered in 7.4 s by gemini-3.1-flash-lite
Sources (0)
Relevance
All passages (8)
The answer cites no passage.
"""

REFUSAL = """
Who is the CEO of Microsoft?
Not found in the filings. Risk Factors sections describe risks; they do not
give figures such as revenue, or names such as the CEO's.
Answered in 4.3 s by gemini-3.1-flash-lite
Sources (0)
The answer cites no passage.
"""


def test_redesign_counts_a_sources_tab_as_a_cited_answer():
    # The failing runs showed Sources (N), the cite caption and a named passage, and not
    # the lowercase "open the 10-K" line the old check required.
    assert "open the 10-K" not in CITED_REDESIGN
    assert live_check.classify(CITED_REDESIGN) == "answered"


def test_old_source_line_still_counts_as_cited():
    assert live_check.classify(CITED_OLD_LAYOUT) == "answered"


def test_an_answer_that_cites_nothing_is_a_problem_even_if_it_mentions_the_link():
    assert "open the 10-K" in UNCITED
    assert live_check.classify(UNCITED) == "problem"


def test_a_source_count_alone_is_not_a_citation():
    shown = "Answered in 3.0 s by m\nSources (3)\nRelevance\nAll passages (8)\n"
    assert live_check.classify(shown) == "problem"


def test_a_refusal_is_not_found_even_though_it_cites_no_passage():
    assert live_check.classify(REFUSAL) == "not found"


def test_a_capitalized_filing_link_counts():
    # The redesign writes "Open the 10-K". The old check looked for "open the 10-K" only.
    shown = (
        "Component shortages could delay production [1].\nAnswered in 4.7 s by m\nOpen the 10-K\n"
    )
    assert live_check.classify(shown) == "answered"


def test_a_page_still_searching_or_an_api_error_is_a_problem():
    spinner = "Searching the filings and writing a cited answer…\nQuestions are logged."
    assert live_check.classify(spinner) == "problem"
    unavailable = "The language model is unavailable right now. Try again in a minute."
    assert live_check.classify(unavailable) == "problem"


def test_a_transient_model_error_is_retried_until_a_cited_answer(clock):
    cited = (
        "Component shortages could delay production [1].\n"
        "Answered in 4.7 s by m\n"
        "Sources (1)\n"
        "[1] Tesla (TSLA_1A_0002)\n"
    )
    page = ScriptedPage(
        clock,
        [
            "The language model is unavailable right now. Try again in a minute.",
            cited,
        ],
    )
    outcome, shown = live_check.ask(page, "What does Tesla say about supply chain risk?")
    assert outcome == "answered"
    assert "Answered in 4.7 s" in shown
    assert page.visits == 2


def test_a_quota_error_is_not_retried(clock):
    page = ScriptedPage(clock, ["The free Gemini quota is used up for today. Try again tomorrow."])
    outcome, _shown = live_check.ask(page, "What does Tesla say about supply chain risk?")
    assert outcome == "problem"
    assert page.visits == 1


class Control:
    def __init__(self, n=0):
        self.n = n

    def count(self):
        return self.n

    def fill(self, value):
        pass

    def click(self):
        pass


class ScriptedFrame:
    def __init__(self, text):
        self.text = text

    def get_by_role(self, role, name=None, **kwargs):
        return Control(0)

    def get_by_label(self, label):
        return Control(1)

    def locator(self, selector):
        return self

    def inner_text(self, timeout=None):
        return self.text


class ScriptedPage:
    """Each visit shows the next scripted page of text."""

    def __init__(self, clock, texts):
        self.clock, self.texts = clock, list(texts)
        self.visits = 0
        self.frame = ScriptedFrame("")

    @property
    def frames(self):
        return [self.frame]

    def goto(self, url, **kwargs):
        self.frame = ScriptedFrame(self.texts[self.visits])
        self.visits += 1

    def wait_for_timeout(self, ms):
        self.clock[0] += ms / 1000


class FakeLocator:
    def __init__(self, n=0, text=""):
        self.n, self.text = n, text
        self.first = self

    def count(self):
        return self.n

    def click(self):
        pass

    def inner_text(self, timeout=None):
        return self.text


class FakeFrame:
    def __init__(self, url, text="", has_question_box=False):
        self.url, self.text, self.has_question_box = url, text, has_question_box

    def get_by_role(self, role, name=None):
        return FakeLocator(0)

    def get_by_label(self, label):
        return FakeLocator(int(self.has_question_box))

    def locator(self, selector):
        return FakeLocator(text=self.text)


class FakePage:
    """A page that stays blank until it has been reloaded `loads_until_ready` times."""

    def __init__(self, clock, loads_until_ready):
        self.clock, self.loads_until_ready = clock, loads_until_ready
        self.reloads, self.screenshots = 0, []

    @property
    def frames(self):
        ready = self.reloads >= self.loads_until_ready
        return [FakeFrame("https://filings.streamlit.app/", ""),
                FakeFrame("https://filings.streamlit.app/~/+/", "app", ready)]  # fmt: skip

    def wait_for_timeout(self, ms):
        self.clock[0] += ms / 1000

    def reload(self, **kwargs):
        self.reloads += 1

    def screenshot(self, path, full_page=False):
        self.screenshots.append(path)


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(live_check.time, "time", lambda: now[0])
    return now


def test_a_stalled_page_is_reloaded_until_the_app_appears(clock):
    page = FakePage(clock, loads_until_ready=2)
    frame = app_frame_or_exit(page, clock)
    assert frame.has_question_box
    assert page.reloads == 2  # once per RELOAD_SECONDS of blank page
    assert page.screenshots == []


def test_a_page_that_never_loads_fails_with_every_frame_and_a_screenshot(clock):
    page = FakePage(clock, loads_until_ready=10_000)
    with pytest.raises(SystemExit) as failure:
        app_frame_or_exit(page, clock)
    message = str(failure.value)
    assert "did not load within" in message
    assert "https://filings.streamlit.app/: (blank)" in message
    assert "https://filings.streamlit.app/~/+/: app" in message
    assert page.screenshots == [live_check.FAILURE_SCREENSHOT]


def app_frame_or_exit(page, clock):
    return live_check.app_frame(page, clock[0] + live_check.WAKE_SECONDS)
