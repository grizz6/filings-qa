# Filings Q&A

**Ask what 30 large US companies say about the risks they face, and get answers cited to the
exact passages of their SEC filings.**

[![Live app](https://img.shields.io/badge/live%20app-filings.streamlit.app-2a78d6)](https://filings.streamlit.app)
[![CI](https://github.com/grizz6/filings-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/grizz6/filings-qa/actions/workflows/ci.yml)
[![Live app check](https://github.com/grizz6/filings-qa/actions/workflows/live-check.yml/badge.svg)](https://github.com/grizz6/filings-qa/actions/workflows/live-check.yml)

Every US public company files an annual report, the Form 10-K, and its *Risk Factors*
section (Item 1A) lists everything that could hurt the business. It runs to dozens of pages
of dense legal text. General-purpose chatbots answer from memory instead: they can be out of
date, cannot show their source, and answer confidently even when the filing is silent.

Filings Q&A answers only from the filings themselves. Every claim in an answer is numbered
and linked to the passage it came from, and when the filing does not cover a question the app
says "Not found in the filings." instead of guessing.

> **Q:** What does Tesla say about supply chain risk?
>
> **A:** Tesla faces risks regarding the availability of components and suppliers, which could
> lead to production delays, idle facilities, and an inability to fulfill customer
> contracts [8]. …
>
> **Source [8]:** TSLA 10-K, Item 1A

## Highlights

- **30 companies in 8 sectors**, about 1,000 searchable passages, rebuilt from SEC EDGAR by
  GitHub Actions whenever the data code changes
- **92.5% of benchmark questions find the passage holding the answer**, with re-ranking
  lifting ranking quality (MRR) from 0.57 to 0.76, and **all 10 unanswerable questions
  correctly declined**
- **Year-over-year comparison**: each company's Risk Factors compared paragraph by paragraph
  with its previous 10-K
- **Quality gate on every change**: CI fails if retrieval falls below the measured level;
  260 tests

## What you can do

- **Ask** a question and get a cited answer. Each cited passage opens with its supporting
  sentence highlighted, a chart shows how relevant every retrieved passage was, and the
  answer downloads as Markdown. The page address links to the question, and the sidebar keeps
  recent ones.
- **Explore risks** on a heatmap of twelve risk topics across all companies, filterable by
  sector. Add your own topics, rank the companies on any topic and read the passage behind
  any cell.
- **Compare** two to four companies on one question, side by side, each answer drawn only
  from that company's filing.
- **See what changed** since last year: which companies rewrote their Risk Factors most, and
  for any company, its new, removed and reworded paragraphs with the wording changes marked.
- **Learn about the data**: what a 10-K is, each company's filing date with a link to the
  document, how answers are made and how to read the scores.
- **Monitor** usage, refusals, response times and weak matches from the question log.

The search can be narrowed by sector or company, and tuned for the number of passages,
re-ranking and answer length, from the sidebar or through the API.

The Risk Explorer and What changed pages use no language model, so they cost nothing to run.

## Companies covered

| Sector | Companies |
|---|---|
| Technology | Apple, Microsoft, Nvidia, Alphabet, Meta Platforms |
| Media & telecom | Netflix, Disney, Verizon |
| Financials | JPMorgan Chase, Bank of America, Goldman Sachs, Visa |
| Healthcare | Pfizer, Johnson & Johnson, UnitedHealth Group, Eli Lilly |
| Energy | Exxon Mobil, Chevron |
| Consumer & retail | Walmart, Amazon, Costco, Nike, Coca-Cola, McDonald's |
| Industrials & transport | Delta Air Lines, Boeing, Caterpillar, UPS |
| Autos | Tesla, Ford Motor |

Companies and sectors are set in `config.yaml`; adding one is a config change.

## How it works

```mermaid
flowchart LR
    subgraph Offline["Data pipeline (GitHub Actions)"]
        A[SEC EDGAR<br/>latest 10-K] --> B[Item 1A.<br/>Risk Factors]
        B --> C[400-word passages]
        C --> D[Embeddings]
        D --> E[(Supabase Postgres<br/>pgvector)]
        P[Previous 10-K] --> PB[Risk Factors]
        B --> X[Paragraph<br/>comparison]
        PB --> X
        X --> E
    end
    subgraph Online["Answering a question"]
        Q[Question] --> F[Detect the company<br/>or use the chosen sectors]
        F --> G[Vector search]
        E --> G
        G --> R[Top 20 passages]
        R --> H[Cross-encoder<br/>keeps the best 8]
        H --> I[Gemini answers<br/>only from them]
        I --> J[Answer with numbered<br/>citations, or<br/>Not found in the filings.]
    end
```

1. **Collect:** the pipeline downloads each company's latest and previous 10-K from SEC
   EDGAR and extracts Item 1A, handling both the usual layout and filings laid out like an
   annual report.
2. **Index:** the latest section is cut into 400-word passages, embedded with
   `all-MiniLM-L6-v2` and stored in Postgres with pgvector.
3. **Compare:** the two years are matched paragraph by paragraph and each paragraph is
   labelled new, removed, reworded or unchanged by how much wording it shares.
4. **Answer:** a question is searched within the company it names, the 20 closest passages
   are re-ranked by a cross-encoder (`ms-marco-MiniLM-L-6-v2`), and Google Gemini writes an
   answer from the best 8, citing each one it uses.

## Results

Measured on a 50-question benchmark about the first ten companies, against the filings of
November 2026: 40 questions with a known answer, each checked word for word against the
filing, and 10 that the filings do not answer. Setups A to C change one setting at a time;
the last two rows each change one setting from C.

| Setup | Chunk size | Passages | Re-ranked | Right passage found | Ranking (MRR) | Answer cites it | Correctly declined |
|---|---|---|---|---|---|---|---|
| A | 200 words | 5 | No | 72.5% | 0.52 | 72.5% | 10/10 |
| B | 400 words | 5 | No | 80% | 0.56 | 80% | 10/10 |
| C | 400 words | 8 | No | 90% | 0.57 | 90% | 10/10 |
| C with `bge-small` embeddings | 400 words | 8 | No | 85% | 0.67 | 85% | 10/10 |
| **Live app** | **400 words** | **8** | **Top 20 → 8** | **92.5%** | **0.76** | **92.5%** | **10/10** |

- **Right passage found:** a retrieved passage contains the quote that answers the question.
- **Answer cites it:** the final answer cites a passage containing that quote, so it rests on
  the text that holds the fact.
- Larger chunks and more passages lifted the right-passage rate from 72.5% to 90%.
  Re-ranking then moved the right passage higher and found one more. A stronger embedding
  model on its own did worse.

Experiments are tracked in MLflow and can be rerun from the Experiments workflow. The live
app answered in a median of about 5.5 seconds per question over 30 days, measured before
re-ranking was added.

## API

The Streamlit app calls a FastAPI service, which can also be used directly:

| Endpoint | Returns |
|---|---|
| `POST /ask` | A cited answer. Optional `settings`: `companies`, `sectors`, `passages` (1 to 12), `rerank`, `detail` (`short` or `detailed`). |
| `GET /risk-map`, `POST /risk-map` | Risk topics scored across all companies; POST adds your own topics. |
| `GET /changes`, `GET /changes/{ticker}` | How much each company's Risk Factors changed, and one company's changed paragraphs. |
| `GET /companies` | Each company's sector, latest 10-K date and link, and indexed passages. |
| `GET /stats` | Usage and quality figures from the question log. |
| `GET /health` | Settings, and whether the required secrets are configured. |

## Run it yourself

Requires Python 3.11 and three settings, as environment variables or Streamlit secrets:

| Name | Used for |
|---|---|
| `SEC_USER_AGENT` | Your name and email, which SEC EDGAR requires on every request |
| `SUPABASE_DB_URL` | A Postgres connection string with the pgvector extension available |
| `GEMINI_API_KEY` | A Google AI Studio key for writing answers |

Build the data:

```bash
pip install -r requirements-index.txt
python -m src.download && python -m src.parse && python -m src.chunk && python -m src.index
python -m src.download --previous && python -m src.parse --previous && python -m src.changes
```

Start the app:

```bash
pip install -r app/requirements.txt
streamlit run app/Ask.py
```

Run the checks:

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

`Dockerfile` packages the API and the app together, with the models built in.

## Repository structure

```
src/        Data pipeline, retrieval, answers, year-over-year changes, evaluation and API
app/        Streamlit pages: Ask, Risk Explorer, Compare, What changed, About, Monitoring
eval/       Benchmark questions, experiment settings and quality thresholds
checks/     Automated checks of the live app
tests/      Unit tests
.github/    GitHub Actions: CI, data pipeline, experiments, live checks and monitoring
```

## Limits

- Only the Risk Factors section is read, so the app cannot give figures such as revenue.
- Answers reflect each company's latest 10-K, which can be up to a year old.
- The benchmark covers the first ten companies; the other twenty are not yet measured.
- Answers are written by a language model; check the cited passages before relying on one.
  This is a research aid, not investment advice.

## Built with

Developed with [Claude Code](https://claude.com/claude-code) and Cursor as AI pair programmers.
