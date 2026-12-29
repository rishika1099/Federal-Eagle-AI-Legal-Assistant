"""Evaluate U.S. Code retrieval on the queries the intake agent really produced.

    python -m evaluation.runners.run_agent_eval        # first: writes intake.json
    python -m evaluation.runners.run_retrieval_eval    # then: all datasets, all configurations

Every configuration sees results fused across ALL of a case's queries. The headline metric is
strict: primary_hit@k counts a case only when a MAIN statute is in the top k.
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

from ..metrics.retrieval import evaluate_run
from .run_agent_eval import SEARCH_SETS, load_cases

ROOT = Path(__file__).resolve().parents[2]
INTAKE_PATH = ROOT / "evaluation" / "results" / "intake.json"
OUT_PATH = ROOT / "evaluation" / "results" / "retrieval.json"
TOP_K = 10

# name -> (what the retriever is given, which rankers run, LLM rerank?)
CONFIGS = {
    "full_system": ("intake", ("semantic", "bm25", "citation"), True),
    # Same, with every citation the model recalled from memory removed from its queries.
    "no_recalled_citations": ("intake_uncited", ("semantic", "bm25"), True),
    "no_rerank": ("intake", ("semantic", "bm25", "citation"), False),
    "semantic_only": ("intake", ("semantic",), False),
    "bm25_only": ("intake", ("bm25",), False),
    # No LLM anywhere: the raw scenario, split into sentences.
    "no_llm_at_all": ("scenario", ("semantic", "bm25"), False),
}


def retrieve(case: Dict, intake: Dict, config: str) -> List[str]:
    from tools import usc_sections_search_tool as usc

    source, rankers, use_rerank = CONFIGS[config]
    if source == "scenario":
        queries = [case["scenario"]] + re.split(r"(?<=[.!?])\s+", case["scenario"])
    else:
        queries = intake.get("search_queries") or [case["scenario"]]
    if source == "intake_uncited":
        queries = [q for q in (usc.CITATION_RE.sub(" ", q).strip() for q in queries) if q]
    pool = [usc._to_result(sid, cid) for sid, cid in usc.fuse(queries, rankers, limit=usc._POOL)]
    if use_rerank:
        pool = usc.rerank(pool, "\n".join([intake.get("summary", ""), *queries]), usc._TOP_K)
    return [r["citation"] for r in pool]


def main():
    load_dotenv()
    from tools.reliability import llm_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(SEARCH_SETS))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    intake = json.loads(INTAKE_PATH.read_text())
    if intake["model"] != llm_model():
        raise SystemExit(f"intake.json was made with {intake['model']}; re-run run_agent_eval first")
    report = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    if report.get("model") != llm_model():
        report = {"model": llm_model(), "summary": {}, "per_case": {}}

    for name in args.datasets.split(","):
        cases = load_cases(name)
        for config in args.configs.split(","):
            with ThreadPoolExecutor(args.workers) as pool:
                found = list(pool.map(
                    lambda c: retrieve(c, intake["predictions"][name][c["id"]], config), cases))
            runs = [{"case_id": c["id"], "retrieved": r[:TOP_K], "expected_statutes": c["expected_statutes"],
                     # Was the right answer even among the candidates the reranker saw?
                     "primary_in_pool": bool(set(r) & set(c["expected_statutes"]["primary"]))}
                    for c, r in zip(cases, found)]
            summary = evaluate_run(runs, ks=(1, 3, 5, 10))
            summary["primary_in_pool"] = sum(r["primary_in_pool"] for r in runs) / len(runs)
            report["summary"].setdefault(name, {})[config] = summary
            report["per_case"].setdefault(name, {})[config] = runs
            OUT_PATH.write_text(json.dumps(report, indent=1, ensure_ascii=False))
            print(f"{name:10} {config:14} n={len(runs)} " + " ".join(
                f"{m}={summary[m]:.2f}" for m in
                ("primary_hit@1", "primary_hit@3", "primary_hit@5", "primary_mrr", "recall@5", "primary_in_pool")),
                flush=True)


if __name__ == "__main__":
    main()
