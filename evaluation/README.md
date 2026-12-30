# Federal Eagle: evaluation harness

Results are in [results/README.md](results/README.md). This page explains what is measured and how to run it.

## Test sets

| File | Cases | Role |
|---|---|---|
| `data/doj.json` | 96 test, 98 development | **Headline set for search.** Real federal cases from Department of Justice press releases, labeled with the statutes each release cites. A model rewrote each story without names, charges or citations. Built by `data/doj_builder.py`. |
| `data/heldout.json` | 50 | **Full-pipeline set.** Written before the search system was changed, never used for tuning. Covers employment, housing, immigration, environment, consumer, bankruptcy, export, election and criminal law. |
| `data/adversarial.json` | 24 | **Tricky inputs.** Local disputes, vague requests, made-up laws, hidden instructions, and facts that rule out the obvious charge. Never used for tuning. |
| Published benchmarks | 272 and 18 | LegalBench `sara_entailment` (tests the model's reasoning) and the U.S. Code questions of Firecrawl legal-retrieval (tests search). Made by others and not stored here. |
| `data/synthetic.json` | 29 | Development. Scenarios and labels written by gpt-4o-mini, so some labels are debatable. |
| `data/ground_truth.json` | 8 | Development. The demo scenarios from `main.py`. |

Labels outside `doj.json` were written by AI models. Every held-out citation was checked to exist in the parsed U.S. Code, but no person has reviewed the choice of statutes yet (`"human_reviewed": false`).

**Rule:** tune on `doj_dev`, `synthetic` and `original` only. If a prompt, index setting or ranking rule is ever changed because of a `heldout` or `doj_test` case, that set becomes a development set and a new one is needed.

## What is measured

| Stage | Metric | Meaning |
|---|---|---|
| Search | `primary_hit@k` | A **main** statute is in the top k. Related statutes do not count. Reported with a 95% Wilson interval. |
| Search | `primary_in_pool` | A main statute was among the 40 candidates before reranking. |
| Search | recall@k, precision@k, MRR, MAP, nDCG | Standard ranking metrics over main and secondary statutes. |
| Intake | case type, legal domain | Exact match, and word overlap with the accepted labels. |
| Intake | hooks F1 | Word overlap with labeled hooks (development sets only). |
| Drafter | `citation_exists_in_code`, `citation_faithfulness` | The cited section is in the U.S. Code and came from the search step. Citations are copied by code, so anything below 100% is a bug. |
| Drafter | `claim_check` | Share of explanations where every supporting quote was confirmed by code, and share corrected before the user sees them. This is the app checking itself, so it is not a quality score. |
| Tricky inputs | `adversarial` | Fixed rules per case, for example: no strong fit claimed, says no clear federal matter, does not repeat the made-up law. |
| Drafter | schema, format | Required structure and plain-text draft rules. |
| Drafter | LLM judge: `faithfulness` | "Why relevant" claims follow from the facts and statute text. |
| Drafter | LLM judge: `specific`, `needless_doubt` | The claim ties a stated fact to a specific rule, and does not question something the facts already settle or a side issue. These stop `faithfulness` from being won with vague wording. |
| Precedent | `with_confirmed_quote`, trusted source | Code found the quoted ruling word for word in the opinion, and the link is a known legal site. |
| Precedent | `same_legal_question` | Share the model marked as deciding the same question, rather than only similar conduct. |
| Judge | `judge_model` | An OpenAI model grades the Gemini pipeline, because a model tends to be lenient with its own family. Set with `FEDERAL_EAGLE_JUDGE_MODEL`. |
| Cost | tokens, dollars, seconds | Provider token counts on every call and measured stage times. No estimates. |

A draft that cannot be used is listed in `failed_cases` and lowers the schema score. It is not mixed into the citation scores.

## Running it

```bash
pip install -r evaluation/requirements-eval.txt
python -m evaluation.runners.run_e2e_eval --mock          # scoring code only, no keys
python -m evaluation.runners.run_agent_eval               # writes results/intake.json
python -m evaluation.runners.run_retrieval_eval           # needs intake.json, writes results/retrieval.json
python -m evaluation.runners.run_e2e_eval --dataset heldout --judge    # writes results/e2e.json
python -m evaluation.runners.run_e2e_eval --dataset adversarial        # adds the tricky inputs
python -m evaluation.runners.run_e2e_eval --timing 10                  # speed, one case at a time
python -m evaluation.runners.build_results_md             # writes results/README.md and charts
```

Published benchmarks (download first; Firecrawl asks that its questions are never published in readable form):

```bash
curl -L -o test.tsv https://huggingface.co/datasets/nguha/legalbench/resolve/main/data/sara_entailment/test.tsv
curl -L -o legal-retrieval-public.jsonl https://raw.githubusercontent.com/firecrawl/benchmark-legal-retrieval/HEAD/dataset/legal-retrieval-public.jsonl
python -m evaluation.runners.run_external_eval --legalbench test.tsv --firecrawl legal-retrieval-public.jsonl
```

The end-to-end run saves each case as it finishes. If it is interrupted, continue with `--resume <run folder>`.

Extra cases: `python -m evaluation.data.synthetic_generator` writes LLM-labeled scenarios (needs `OPENAI_API_KEY`).
