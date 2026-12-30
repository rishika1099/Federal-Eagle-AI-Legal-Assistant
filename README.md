# 🦅 Federal Eagle

### An AI-powered U.S. Federal Law Analysis Assistant

**Federal Eagle** is a multi-agent legal analysis assistant that helps users understand the potential U.S. federal law implications of real-world scenarios. It combines structured legal reasoning, semantic statute retrieval, checked court precedents, and practical document drafting, all in one Streamlit interface.

> ⚠️ **Disclaimer**: Federal Eagle is for educational and internal analysis purposes only and does NOT provide legal advice.

---

## ✨ What Federal Eagle Does

Given a plain-English description of a situation, Federal Eagle can:

* 🔍 Summarize the legal issue and classify the case type
* ⚖️ Identify why the matter may fall under U.S. federal jurisdiction
* 📚 Retrieve relevant U.S. Code (USC) sections from the full Code (53 titles, 51,015 sections in force) using semantic search, keyword search and LLM reranking
* 🧩 Break statutes into elements and assess whether they appear met, unmet, or unclear
* 🔎 Check every explanation against the facts and the law, with exact quotes you can open
* 🏛️ Find up to 3 related federal court decisions in 38,698 saved opinions and on trusted legal sites, each with a quote confirmed in the opinion
* 📄 Generate a practical draft document (memo, issue outline, or internal summary)
* ⬇️ Export drafts as Word or text files

All results are structured, explainable, and designed to support human decision-making.

---

## 🏛️ Architecture

### High-level data flow

![Federal Eagle architecture: Intake turns the story into facts and five to ten search queries. Statute search looks through the full U.S. Code by meaning, keywords and citation, then reranks the results. Three jobs then run at the same time: a legal analysis, a draft document, and an optional precedent search in saved court opinions and on trusted legal sites. A claim check requires an exact quote for every statement in the analysis, and plain code confirms each quote. The Streamlit app shows the finished report. A background worker saves every step, so an interrupted run continues where it stopped.](docs/architecture.svg)

<details>
<summary>Same flow with file names, inputs and outputs</summary>

```
                              User scenario (free text)
                                         |
                    app.py: safety checks, rate limit, logging
                                         |
                    tools/jobs.py: job queue and background worker
                                         |
                                         v
+------------------------------------------------------------------------------+
|                               crew.py: analyze()                             |
|                                                                              |
|  1. Case Intake Agent                                                        |
|     Facts, case type, federal hooks, 5 to 10 search queries                  |
|                 |                                                            |
|                 v                                                            |
|  2. Statute search (plain code plus one rerank call)                         |
|     a. for EVERY query: semantic search, BM25 keywords, citation lookup      |
|     b. reciprocal rank fusion, top 40; every query keeps a few seats         |
|     c. LLM rerank, best 5 sections kept                                      |
|                 |                                                            |
|        +--------+-------------------+---------------------------+            |
|        v                            v                           v            |
|  3a. Legal Analyst           3b. Document Drafter     3c. Precedent search   |
|      why each law fits,          memo, letter or          optional, saved    |
|      elements, open facts        outline                  opinions + web     |
|        |                            |                           |            |
|        v                            |                           |            |
|  4. Claim check, one call per       |                           |            |
|     statute, exact quotes           |                           |            |
|     confirmed by code               |                           |            |
|        +--------+-------------------+---------------------------+            |
|                 v                                                            |
|  5. assemble(): citations, titles and excerpts are copied from the U.S.      |
|     Code by code, never typed by the model                                   |
+------------------------------------------------------------------------------+
                                         |
                                         v
        Streamlit tabs: Summary, Statutes, Elements, Precedents, Draft + export
```

</details>

### Offline data preparation (run once before first use)

```
usc/*.xml                usc_parser.py              usc_complete.json
(uscode.house.gov)  -->  real chapters,        -->  51,015 sections
                         full section numbers              |
                                                           v
                                              usc_vectordb_builder.py
                                              splits sections into 222,999
                                              chunks of 150 words
                                                           |
                                +--------------------------+-------------+
                                v                                        v
                     ChromaDB (MiniLM vectors)          usc_text.sqlite3 (BM25 index
                                                        and the official text)
```

Chunking matters because the embedding model only reads about the first 200 words of its input, and about half of the sections are longer than that.

---

## 🤖 Per-agent detail

| Step | Uses | Job |
|---|---|---|
| Case Intake agent | LLM | Extract facts, classify case type, identify federal hooks, write 5 to 10 search queries, including separate ones for add-on charges such as conspiracy. |
| Statute search | code, 1 LLM call | Search with all queries at once, merge, rerank, keep the best 5. No agent sits in between. |
| Legal Analyst agent | LLM | Say why each statute may apply, how well it fits, and which facts are missing. Say so when nothing federal is clear. |
| Claim check | 1 LLM call per statute, code | Look for mistakes in each explanation, correct them, and confirm every supporting quote word for word. |
| Document Drafter agent | LLM | Write the memo, letter or outline. |
| Precedent search | code, Tavily, up to 6 LLM calls | Search the saved opinions and the web, pick the closest, then read each one. Code drops any decision whose quoted ruling is not in the opinion. Can be switched off. |

The last four run at the same time, except that the claim check waits for the analysis. All steps share one model setting (`FEDERAL_EAGLE_MODEL`) at temperature 0. If the precedent search or the claim check fails, the report is still delivered and says so.

### Built to keep running

* **Background workers.** The app puts each analysis in a small SQLite queue and a separate worker process runs it. Closing the browser tab or restarting the app does not stop it.
* **Resume.** Every finished step is saved. If a worker dies, another one continues from the last finished step, up to 3 attempts.
* **Backup requests.** Some model requests stall for a minute or more. If there is no answer after a few seconds, a second, slightly different copy is sent and the first answer wins.
* **Tracing and monitoring.** Every run has its own log with tokens, cost and seconds per step. `python -m tools.observability 7` summarizes the last 7 days: runs, failures, slowest steps, cost and claim-check results.
* **Versioned law index.** `python usc_vectordb_builder.py --update` checks uscode.house.gov for a newer release, downloads it and re-embeds only the sections that changed. The old index is kept, and `--rollback` brings it back.

---

## 📦 Tech Stack

* **Python 3.11**
* **Streamlit** for the interactive UI
* **CrewAI** for multi-agent orchestration
* **Gemini on Vertex AI** or **OpenAI** models, chosen with one setting
* **ChromaDB** for semantic statute search and **SQLite FTS5** for BM25 keyword search
* **sentence-transformers (all-MiniLM-L6-v2)** for embeddings
* **Caselaw Access Project** (Harvard) for saved court opinions, and the **Tavily API** for newer ones
* **python-docx** for Word document export

---

## 🛠️ Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/rishika1099/Federal-Eagle-AI-Legal-Assistant.git
cd Federal-Eagle-AI-Legal-Assistant
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Add API keys

Create a `.env` file in the repo root with a Tavily key and ONE of the two model options:

```
TAVILY_API_KEY=tvly-...

# Option A: Gemini on Vertex AI (used for the published results).
# First run: gcloud auth application-default login
FEDERAL_EAGLE_MODEL=gemini-3.8-flash
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=global

# Option B: OpenAI
# FEDERAL_EAGLE_MODEL=gpt-4o-mini
# OPENAI_API_KEY=sk-...
```

### 3. Build the search index (one time)

The U.S. Code XML files are stored with Git LFS, so run `git lfs pull` if the files in `usc/` look tiny.

```bash
python usc_parser.py              # about 15 seconds
python usc_vectordb_builder.py    # 25 to 45 minutes on a laptop GPU
```

The files in git are the December 2025 release (Public Law 119-59). The published results use Public Law 119-162, so run this next to get the current law:

```bash
python usc_vectordb_builder.py --update
```

The builder can be stopped and restarted: finished batches are kept. The index needs about 1.5 GB of disk.

### 4. Download the court opinions (optional, one time)

```bash
python caselaw_builder.py         # about 2 GB to download, then about 90 seconds to index
```

This gets the Supreme Court since 1950 and the federal appeals courts since 2010 from Harvard's [Caselaw Access Project](https://case.law). The appeals court volumes end in early 2018. Without this step the app searches only the web for precedents.

---

## ▶️ Running the app

```bash
streamlit run app.py
```

The app has example scenarios and accepts free text. Measured cost and time per case are in the [evaluation results](evaluation/results/README.md).

### Command-line mode

```bash
python main.py wire_fraud          # one of the named test cases
python main.py all                 # run all 8 test cases sequentially
python main.py wire_fraud --no-precedents   # faster and cheaper
```

---

## 🧪 Evaluation

Results, charts and every individual case: **[evaluation/results](evaluation/results/README.md)**.

<!-- RESULTS -->
| What was measured | Test cases | Result (95% interval) |
|---|---|---|
| Search ranks a prosecutor-cited statute first | 96 real cases | 56% (46% to 66%) |
| Search puts a prosecutor-cited statute in the top 5 | 96 real cases | 94% (87% to 97%) |
| Full pipeline lists the right statute first | 50 AI-written cases | 90% (79% to 96%) |
| Cited statutes that exist in the U.S. Code | 50 AI-written cases | 100% |
| "Why relevant" explanations fully supported by the facts (LLM judge) | 50 AI-written cases | 85% |
| LLM cost per case | 50 AI-written cases | $0.053 |
| LegalBench tax-law reasoning (`sara_entailment`) | 272 published questions | 96.0% balanced accuracy |
| Tricky inputs handled correctly | 24 written tests | 24 of 24 |
| Time per case, one at a time | 10 AI-written cases | 25s (median) |
<!-- /RESULTS -->

Search is tested on real cases from Department of Justice press releases, labeled with the statutes prosecutors cited. The full pipeline is tested on 50 fact patterns written by an AI assistant and not reviewed by a lawyer, plus 24 tricky inputs. LegalBench is a published benchmark made by others; here it tests the model's reasoning, not the search. Explanations are graded by a model from a different company (OpenAI) than the one that writes them (Google).

```bash
pip install -r evaluation/requirements-eval.txt
python -m pytest tests                                                 # unit tests, no keys needed
python -m evaluation.runners.run_e2e_eval --mock                       # checks the scoring code, no keys needed
python -m evaluation.runners.run_agent_eval                            # intake agent
python -m evaluation.runners.run_retrieval_eval                        # statute search, with ablations
python -m evaluation.runners.run_e2e_eval --dataset heldout --judge    # full pipeline
python -m evaluation.runners.run_e2e_eval --dataset adversarial        # tricky inputs
python -m evaluation.runners.build_results_md                          # results page and charts
```

---

## 📂 Repository layout

```
.
├── app.py                            # Streamlit UI entry point
├── crew.py                           # The pipeline: steps, parallel parts, final assembly
├── main.py                           # CLI runner with 8 named test scenarios
├── agents/                           # Agent definitions (intake, analyst, document drafter)
├── tasks/                            # Agent prompts, claim_check.py and the precedent step
├── tools/
│   ├── usc_sections_search_tool.py   # Fused USC search, rerank, official text
│   ├── caselaw_search_tool.py        # Search over the saved court opinions
│   ├── legal_precedent_search_tool.py# Web search (Tavily) limited to trusted legal sites
│   ├── reliability.py                # Model setting, backup requests, rate limiter, Tavily cache
│   ├── jobs.py                       # Job queue and background workers
│   ├── observability.py              # JSON logs, tokens, stage times, monitoring report
│   └── safety.py                     # Input checks
├── usc_parser.py                     # USC XML to JSON (run once)
├── usc_vectordb_builder.py           # JSON to search index (run once)
├── caselaw_builder.py                # Court opinions: download and index (run once)
├── usc/                              # Source USC XML files (Git LFS)
├── usc_complete.json                 # Parsed sections (generated, not in git)
├── chroma_db/                        # Search index (generated, not in git)
├── caselaw/                          # Court opinions and their index (downloaded, not in git)
├── tests/                            # Unit tests (no keys needed)
├── evaluation/                       # Eval harness (metrics, runners, ground truth)
│   ├── data/
│   ├── metrics/
│   ├── runners/
│   ├── results/
│   └── README.md
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration reference

| Env var | Default | Effect |
|---|---|---|
| `FEDERAL_EAGLE_MODEL` | `gpt-4o-mini` | Model for every LLM step. Names starting with `gemini` use Vertex AI. |
| `OPENAI_API_KEY` | none | Needed for OpenAI models. Also turns on the OpenAI moderation check on user input. |
| `GOOGLE_CLOUD_PROJECT` | none | Needed for Gemini models. |
| `GOOGLE_CLOUD_LOCATION` | `global` | Vertex AI location. |
| `TAVILY_API_KEY` | required | Used by the precedent search tool. |
| `PERSIST_DIRECTORY_PATH` | `./chroma_db` | Where the search index lives. |
| `CASELAW_PATH` | `./caselaw` | Where the court opinions and their index live. |
| `USC_COLLECTION_NAME` | `usc_complete` | Chroma collection name. |
| `USC_SEARCH_TOP_K` | `8` | Sections returned by the search tool. |
| `USC_RERANK` | `true` | LLM reranking. `false` is cheaper and less accurate. |
| `USC_RERANK_POOL` | `40` | Candidates shown to the reranker. |
| `TAVILY_MAX_RESULTS` | `8` | Max raw results from Tavily before filtering. |
| `TAVILY_SEARCH_DEPTH` | `advanced` | `basic` is cheaper and faster. |
| `FEDERAL_EAGLE_ENABLED` | `true` | `false` switches the app off. |
| `FEDERAL_EAGLE_LOG_DIR` | `logs` | Where run logs are written. |
| `FEDERAL_EAGLE_JUDGE_MODEL` | `gpt-5.4-2026-03-05` | Evaluation judge. Use a different company than the pipeline model. |
| `FEDERAL_EAGLE_WORKERS` | `1` | Background workers, which is also how many analyses run at once. |
| `FEDERAL_EAGLE_JOBS_DB` | `logs/jobs.sqlite` | The job queue. |
| `FEDERAL_EAGLE_JOB_STALE_S` | `30` | Seconds without a sign of life before another worker takes over a job. |
| `FEDERAL_EAGLE_JOB_KEEP_S` | `86400` | Finished jobs are deleted after this many seconds. |
| `FEDERAL_EAGLE_WORKER_IDLE_S` | `1800` | An idle worker stops after this many seconds. |
| `FEDERAL_EAGLE_MAX_CALLS_PER_SESSION` | `10` | Analyses allowed per browser session in each window. A new session resets it. |
| `FEDERAL_EAGLE_RATE_WINDOW_S` | `600` | Length of that window in seconds. |

---

## 🚧 Known limitations

* Federal Eagle does NOT replace a lawyer.
* The precedent search returns an empty list rather than a weak match.
* Precedents may no longer be good law. The model leaves out decisions it knows were overruled, but nothing checks this against a citator, and the review found one that had been overruled in part.
* Quotes and statute citations are confirmed to be real. That does not prove a statute applies, or that an explanation is right.
* The job queue is a local SQLite file, so it serves one machine. Several servers would need a shared queue.
* The legal content has not been reviewed by a lawyer.
* The Code has 53 titles with content (Title 53 is reserved and empty). Court rules and the Title 5, 11, 28 and 50 appendices are not searchable.
* Outputs improve with more specific user input. Vague scenarios produce vague hooks and broader statute lists.
* Logs and the job queue in `logs/` include the text users submit. Treat that folder as private.

---

## 🦅 Why "Federal Eagle"?

The eagle represents U.S. federal authority, sharp oversight, and a high-level perspective. Federal Eagle does not argue cases, it helps you see the legal landscape clearly.

---

## 📜 License

© 2026 Rishika Mamidibathula. All rights reserved.

This project is proprietary and confidential. Use, copying, modification, or distribution is not permitted without explicit permission.
