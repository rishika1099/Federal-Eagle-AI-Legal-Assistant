# Federal Eagle: evaluation harness

Results are in [results/README.md](results/README.md). This page explains what is measured and how to run it.

## Test sets

| File | Cases | Role |
|---|---|---|
| `data/heldout.json` | 50 | **Headline set.** Written before the search system was changed, never used for tuning. Covers employment, housing, immigration, environment, consumer, bankruptcy, export, election and criminal law. |
| `data/synthetic.json` | 29 | Development. Scenarios and labels written by gpt-4o-mini, so some labels are debatable. |
| `data/ground_truth.json` | 8 | Development. The demo scenarios from `main.py`. |

All labels were written by AI models. Every held-out citation was checked to exist in the parsed U.S. Code, but no person has reviewed the choice of statutes yet (`"human_reviewed": false`).

**Rule:** if a prompt, index setting or ranking rule is ever changed because of a held-out case, that set becomes a development set and a new one is needed.

## What is measured

| Stage | Metric | Meaning |
|---|---|---|
| Search | `primary_hit@k` | A **main** statute is in the top k. Related statutes do not count. Reported with a 95% Wilson interval. |
| Search | `primary_in_pool` | A main statute was among the 40 candidates before reranking. |
| Search | recall@k, precision@k, MRR, MAP, nDCG | Standard ranking metrics over main and secondary statutes. |
| Intake | case type, legal domain | Exact match, and word overlap with the accepted labels. |
| Intake | hooks F1 | Word overlap with labeled hooks (development sets only). |
| Drafter | `citation_exists_in_code` | The cited section is in the U.S. Code. |
| Drafter | `citation_faithfulness` | The cited section came from the search step. |
| Drafter | `excerpt_grounding_before_repair` | The model's own quote matches the official text, scored before the app swaps in the real wording. |
| Drafter | schema, format | Required structure and plain-text draft rules. |
| Drafter | LLM judge: `faithfulness` | "Why relevant" claims follow from the facts and statute text. |
| Drafter | LLM judge: `specific`, `needless_doubt` | The claim ties a stated fact to a specific rule, and does not question something the facts already settle or a side issue. These stop `faithfulness` from being won with vague wording. |
| Precedent | trusted source, opinion page | URL and title checks only. Holdings are not verified. |
| Cost | tokens, dollars, seconds | Provider token counts on every call and measured stage times. No estimates. |

A draft that cannot be used is listed in `failed_cases` and lowers the schema score. It is not mixed into the citation scores.

## Running it

```bash
pip install -r evaluation/requirements-eval.txt
python -m evaluation.runners.run_e2e_eval --mock          # scoring code only, no keys
python -m evaluation.runners.run_agent_eval               # writes results/intake.json
python -m evaluation.runners.run_retrieval_eval           # needs intake.json, writes results/retrieval.json
python -m evaluation.runners.run_e2e_eval --dataset heldout --judge    # writes results/e2e.json
python -m evaluation.runners.build_results_md             # writes results/README.md and charts
```

The end-to-end run saves each case as it finishes. If it is interrupted, continue with `--resume <run folder>`.

Extra cases: `python -m evaluation.data.synthetic_generator` writes LLM-labeled scenarios (needs `OPENAI_API_KEY`).
