# 🦅 Federal Eagle

### An AI-powered U.S. Federal Law Analysis Assistant

**Federal Eagle** is a multi-agent legal analysis assistant that helps users understand the potential U.S. federal law implications of real-world scenarios. It combines structured legal reasoning, semantic statute retrieval, conservative precedent discovery, and practical document drafting, all in one Streamlit interface.

> ⚠️ **Disclaimer**: Federal Eagle is for educational and internal analysis purposes only and does NOT provide legal advice.

---

## ✨ What Federal Eagle Does

Given a plain-English description of a situation, Federal Eagle can:

* 🔍 Summarize the legal issue and classify the case type
* ⚖️ Identify why the matter may fall under U.S. federal jurisdiction
* 📚 Retrieve relevant U.S. Code (USC) sections from the full Code (53 titles, 50,819 sections in force) using semantic search, keyword search and LLM reranking
* 🧩 Break statutes into elements and assess whether they appear met, unmet, or unclear
* 🏛️ Find up to 3 related federal court opinions on trusted legal sites (check them yourself: holdings are not verified)
* 📄 Generate a practical draft document (memo, issue outline, or internal summary)
* ⬇️ Export drafts as Word or text files

All results are structured, explainable, and designed to support human decision-making.

---

## 🏛️ Architecture

### High-level data flow

![Federal Eagle architecture: Four agents run in order. Intake turns the story into facts and four to six search queries. Statute search looks through the full U.S. Code by meaning, keywords and citation, then reranks the results. Precedent search uses Tavily on trusted legal sites. The drafter writes the analysis. Plain code then looks up every citation and replaces each quote with the official text before the Streamlit app shows it.](docs/architecture.svg)

<details>
<summary>Same flow with file names, inputs and outputs</summary>

```
                              User scenario (free text)
                                         |
                       app.py: safety checks, rate limit, logging
                                         |
                                         v
+------------------------------------------------------------------------------+
|                    CrewAI sequential pipeline (crew.py)                      |
|                                                                              |
|  1. Case Intake Agent                                                        |
|     Facts, case type, federal hooks, 4 to 6 search queries                   |
|                 |                                                            |
|                 v                                                            |
|  2. USC Retrieval Agent  <---->  USC Search Tool (one call, all queries)     |
|     Picks the best 3 to 5         a. for EVERY query: semantic search,       |
|                 |                    BM25 keyword search, citation lookup    |
|                 |                 b. reciprocal rank fusion, top 40          |
|                 |                 c. LLM rerank, top 8                       |
|                 v                                                            |
|  3. Precedent Agent      <---->  Tavily search, trusted legal sites only     |
|     Up to 3 federal opinions. The official text of each statute is then      |
|     attached for the drafter (no LLM call)                                   |
|                 |                                                            |
|                 v                                                            |
|  4. Legal Drafter Agent                                                      |
|     Summary, statutes, elements, precedents, next steps, draft document      |
+------------------------------------------------------------------------------+
                                         |
                                         v
        Citation check: every statute is looked up in the parsed U.S. Code.
        Its excerpt is replaced with the official text, and a citation that
        is not in the Code is flagged.
                                         |
                                         v
        Streamlit tabs: Summary, Statutes, Elements, Precedents, Draft + export
```

</details>

### Offline data preparation (run once before first use)

```
usc/*.xml                usc_parser.py              usc_complete.json
(uscode.house.gov)  -->  real chapters,        -->  50,819 sections
                         full section numbers              |
                                                           v
                                              usc_vectordb_builder.py
                                              splits sections into 221,355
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

| Agent | Tools | Job |
|---|---|---|
| Case Intake | none | Extract facts, classify case type, identify federal hooks, write 4 to 6 search queries. |
| USC Retrieval | USC Search Tool | Send all queries in one search, return the best 3 to 5 statutes. |
| Precedent | Tavily legal search | Find up to 3 federal opinions on trusted sites, or return none. |
| Drafter | none | Write the final structured output from the upstream facts, statutes and precedents only. |

All agents share one model setting (`FEDERAL_EAGLE_MODEL`) at temperature 0. Intake and drafter output is enforced by a schema, so it is always valid JSON.

---

## 📦 Tech Stack

* **Python 3.11**
* **Streamlit** for the interactive UI
* **CrewAI** for multi-agent orchestration
* **Gemini on Vertex AI** or **OpenAI** models, chosen with one setting
* **ChromaDB** for semantic statute search and **SQLite FTS5** for BM25 keyword search
* **sentence-transformers (all-MiniLM-L6-v2)** for embeddings
* **Tavily API** for controlled legal precedent search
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

The builder can be stopped and restarted: finished batches are kept. The index needs about 1.5 GB of disk.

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
```

---

## 🧪 Evaluation

Results, charts and every individual case: **[evaluation/results](evaluation/results/README.md)**.

<!-- RESULTS -->
| Held-out test (50 cases) | Result (95% interval) |
|---|---|
| Search puts a right statute first | 92% (81% to 97%) |
| Search puts a right statute in the top 5 | 100% (93% to 100%) |
| Full pipeline lists a right statute first | 94% (84% to 98%) |
| Cited statutes that exist in the U.S. Code | 100% |
| "Why relevant" explanations fully supported by the facts (LLM judge) | 89% |
| LLM cost per case | $0.047 |
| Time per case | 56s (median) |
<!-- /RESULTS -->

The headline test set has 50 fact patterns that were never used for tuning. They were written by an AI assistant and have not been reviewed by a lawyer.

```bash
pip install -r evaluation/requirements-eval.txt
python -m evaluation.runners.run_e2e_eval --mock                       # checks the scoring code, no keys needed
python -m evaluation.runners.run_agent_eval                            # intake agent
python -m evaluation.runners.run_retrieval_eval                        # statute search, with ablations
python -m evaluation.runners.run_e2e_eval --dataset heldout --judge    # full pipeline
python -m evaluation.runners.build_results_md                          # results page and charts
```

---

## 📂 Repository layout

```
.
├── app.py                            # Streamlit UI entry point
├── crew.py                           # CrewAI orchestration (sequential pipeline)
├── main.py                           # CLI runner with 8 named test scenarios
├── agents/                           # Four agent definitions (intake, USC, precedent, drafter)
├── tasks/                            # Task prompts that pair with each agent
├── tools/
│   ├── usc_sections_search_tool.py   # Fused USC search, rerank, citation check
│   ├── legal_precedent_search_tool.py# Tavily wrapper with trusted-domain whitelist
│   ├── reliability.py                # Model setting, rate limiter, kill switch, Tavily cache
│   ├── observability.py              # JSON logs, measured tokens and stage times
│   └── safety.py                     # Input checks
├── usc_parser.py                     # USC XML to JSON (run once)
├── usc_vectordb_builder.py           # JSON to search index (run once)
├── usc/                              # Source USC XML files (Git LFS)
├── usc_complete.json                 # Parsed sections (generated, not in git)
├── chroma_db/                        # Search index (generated, not in git)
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
| `USC_COLLECTION_NAME` | `usc_complete` | Chroma collection name. |
| `USC_SEARCH_TOP_K` | `8` | Sections returned by the search tool. |
| `USC_RERANK` | `true` | LLM reranking. `false` is cheaper and less accurate. |
| `USC_RERANK_POOL` | `40` | Candidates shown to the reranker. |
| `TAVILY_MAX_RESULTS` | `8` | Max raw results from Tavily before filtering. |
| `TAVILY_SEARCH_DEPTH` | `advanced` | `basic` is cheaper and faster. |
| `FEDERAL_EAGLE_ENABLED` | `true` | `false` switches the app off. |
| `FEDERAL_EAGLE_LOG_DIR` | `logs` | Where run logs are written. |
| `FEDERAL_EAGLE_MAX_CALLS_PER_SESSION` | `10` | Analyses allowed per browser session in each window. A new session resets it. |
| `FEDERAL_EAGLE_RATE_WINDOW_S` | `600` | Length of that window in seconds. |

---

## 🚧 Known limitations

* Federal Eagle does NOT replace a lawyer.
* The precedent agent is intentionally conservative: it returns an empty list rather than guess citations.
* The citation check proves a statute exists and is quoted correctly. It does not prove the statute applies.
* The legal content has not been reviewed by a lawyer.
* The Code has 53 titles with content (Title 53 is reserved and empty). Court rules and the Title 5, 11, 28 and 50 appendices are not searchable.
* Outputs improve with more specific user input. Vague scenarios produce vague hooks and broader statute lists.
* Logs in `logs/` include the text users submit. Treat that folder as private.

---

## 🦅 Why "Federal Eagle"?

The eagle represents U.S. federal authority, sharp oversight, and a high-level perspective. Federal Eagle does not argue cases, it helps you see the legal landscape clearly.

---

## 📜 License

© 2026 Rishika Mamidibathula. All rights reserved.

This project is proprietary and confidential. Use, copying, modification, or distribution is not permitted without explicit permission.
