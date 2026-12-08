# Filings Q&A

**Ask questions about the risks major US companies disclose, and get answers cited to the
exact passages of their SEC filings.**

[![Live app](https://img.shields.io/badge/live%20app-filings.streamlit.app-2a78d6)](https://filings.streamlit.app)
[![CI](https://github.com/grizz6/filings-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/grizz6/filings-qa/actions/workflows/ci.yml)
[![Live app check](https://github.com/grizz6/filings-qa/actions/workflows/live-check.yml/badge.svg)](https://github.com/grizz6/filings-qa/actions/workflows/live-check.yml)

## What's inside

- **Data pipeline:** SEC EDGAR 10-K filings of 30 companies in 8 sectors → *Item 1A. Risk
  Factors* → 400-word chunks → `all-MiniLM-L6-v2` embeddings → Supabase Postgres with
  pgvector; each company's previous 10-K is compared paragraph by paragraph with the latest
- **Question answering:** company-aware vector search (top 20 passages) → cross-encoder
  re-ranking keeps the best 8 → Google Gemini writes an answer that cites every passage it uses
- **Web app:** Streamlit (Ask, Risk Explorer, Compare, What changed, About the data and
  Monitoring pages) and a FastAPI service, packaged with Docker and hosted on Streamlit
  Community Cloud
- **Quality:** a verified 50-question benchmark that scores both retrieval and the final
  answers, experiments tracked in MLflow, and an evaluation gate on every change
- **Operations:** GitHub Actions for testing, deployment, daily live checks and
  monitoring; secrets held in encrypted stores and protected by secret scanning and
  row-level security

## The problem

The *Risk Factors* section of a 10-K is where a company lists everything that could hurt its
business. It runs to dozens of pages of dense legal text, so finding what one company says
about one specific risk means reading the whole section. General-purpose chatbots answer
from memory instead: they can be out of date, cannot show where an answer came from, and
will produce a confident answer even when the filing says nothing on the subject.

## The solution

Filings Q&A answers plain-English questions using only the text of each company's latest
10-K. Every statement in an answer is numbered and linked to the passage it came from, so it
can be checked in seconds. When the filing does not cover a question, the app replies
"Not found in the filings." instead of guessing.

> **Q:** What does Tesla say about supply chain risk?
>
> **A:** Tesla faces risks regarding the availability of components and suppliers, which could
> lead to production delays, idle facilities, and an inability to fulfill customer
> contracts [8]. …
>
> **Source [8]:** TSLA 10-K, Item 1A

**Companies covered:** 30 large US companies in 8 sectors.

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

## Using the app

| Page | What it does |
|---|---|
| **Ask** | Ask a question and get a cited answer. Each cited passage opens with the sentence that best supports the answer highlighted, a chart shows how relevant every retrieved passage was, and the answer downloads as Markdown with its sources. The page address links to the question, and the sidebar keeps recent questions. |
| **Risk Explorer** | A heatmap of twelve risk topics across the 30 companies, filterable by sector, scored by how closely each filing has a passage on the topic. Add your own topics, colour by raw or relative score, rank the companies on one topic and read the passage behind any cell. No language model is called, so it is free to use. |
| **Compare** | Ask one question about two to four companies and read their answers side by side, each drawn only from that company's 10-K. |
| **What changed** | How each company's Risk Factors changed since its previous 10-K: the share of paragraphs that are new or reworded for every company, then one company's new, removed and reworded paragraphs, with reworded wording marked word by word. No language model is called. |
| **About the data** | What a 10-K and its Risk Factors section are, every company with its sector, filing date and a link to the 10-K, how answers are made, how to read the scores, and the app's limits. |
| **Monitoring** | Questions per day, refusals, response times and low-confidence searches from the question log. |

**Search settings** (sidebar on Ask and Compare): which sectors and companies to search, how many
passages the answer may use, re-ranking on or off, and short or detailed answers. The same
settings are available to API clients as the optional `settings` field of `POST /ask`.

## How it works

```mermaid
flowchart LR
    subgraph Offline["Indexing (GitHub Actions)"]
        A[SEC EDGAR 10-K] --> B[Item 1A. Risk Factors]
        B --> C[400-word chunks]
        C --> D[Embeddings]
        D --> E[(Supabase Postgres<br/>pgvector)]
    end
    subgraph Online["Answering a question"]
        Q[Question] --> F[Detect the company]
        F --> G[Vector search<br/>in that filing]
        E --> G
        G --> R[Top 20 passages]
        R --> H[Cross-encoder<br/>keeps the best 8]
        H --> I[Gemini: answer only<br/>from the passages]
        I --> J[Answer with numbered<br/>citations, or<br/>Not found in the filings.]
    end
```

## Results

Measured on 50 questions about the first ten companies, against the filings of November 2026
(the other 20 companies were added later and are not in the benchmark): 40 with a known answer, each
checked word-for-word against the filing, and 10 that the filings do not answer. A to C
change one setting at a time; the last two rows each change one setting from C.

| Setup | Chunk size | Passages | Re-ranked | Right passage found | Ranking (MRR) | Answer cites it | Correctly declined |
|---|---|---|---|---|---|---|---|
| A | 200 words | 5 | No | 72.5% | 0.52 | 72.5% | 10/10 |
| B | 400 words | 5 | No | 80% | 0.56 | 80% | 10/10 |
| C | 400 words | 8 | No | 90% | 0.57 | 90% | 10/10 |
| C with `bge-small` embeddings | 400 words | 8 | No | 85% | 0.67 | 85% | 10/10 |
| **Live app** | **400 words** | **8** | **Top 20 → 8** | **92.5%** | **0.76** | **92.5%** | **10/10** |

- **Right passage found:** a retrieved passage contains the quote that answers the question.
- **Answer cites it:** the final answer cites a passage that contains that quote, so the
  answer rests on the text that holds the fact.
- Larger chunks and more passages lifted the right-passage rate from 72.5% to 90%. Re-ranking
  with a cross-encoder then moved the right passage higher (MRR 0.57 → 0.76) and found one
  more. A stronger embedding model on its own did worse.

The live app answers in a median of about 5.5 seconds per question, from search to the
cited answer (over the last 30 days of its question log, before re-ranking was added).

## Repository structure

```
src/        Data pipeline, retrieval, answer generation, evaluation, API and monitoring
app/        Streamlit app: Ask, Risk Explorer, Compare, What changed, About and Monitoring
eval/       Benchmark questions and experiment settings
checks/     Automated checks of the live app
tests/      Unit tests
.github/    GitHub Actions workflows
```
