"""Run the whole crew on every case and score all stages.

    python -m evaluation.runners.run_e2e_eval --dataset heldout --judge
    python -m evaluation.runners.run_e2e_eval --dataset original --cases wire_fraud
    python -m evaluation.runners.run_e2e_eval --dataset heldout --resume logs/e2e_heldout_...
    python -m evaluation.runners.run_e2e_eval --mock      # no keys, checks the scoring code only

Each finished case is saved to the run folder, so an interrupted run can be resumed. Cases run
in separate processes, which keeps per-case token counts and stage times separate.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from ..metrics.cost_latency import aggregate_cost_latency
from ..metrics.drafter import evaluate_drafter_run
from ..metrics.intake import evaluate_intake_run, parse_loose_json
from ..metrics.precedent import evaluate_precedent_run
from ..metrics.retrieval import evaluate_run as evaluate_retrieval
from ..metrics.retrieval import normalize_citation
from .run_agent_eval import DATASETS, load_cases

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "evaluation" / "results" / "e2e.json"
STAGES = ("intake", "usc", "precedent", "drafter")


def run_case(case: Dict) -> Dict[str, Any]:
    """One full crew run. Returns raw stage outputs plus measured usage."""
    load_dotenv()
    from crew import legal_assistant_crew
    from tools.observability import get_logger, new_run, start_usage_tracking, usage_snapshot
    from tools.usc_sections_search_tool import get_section

    run_id = new_run(label=f"e2e_{case['id']}")
    start_usage_tracking(get_logger(run_id))
    t0 = time.perf_counter()
    result = legal_assistant_crew.kickoff(inputs={"user_input": case["scenario"]})
    duration = time.perf_counter() - t0

    parts = {}
    for stage, output in zip(STAGES, result.tasks_output):
        ok, parsed = parse_loose_json(output.raw)
        parts[stage] = parsed if ok and isinstance(parsed, dict) else {"_raw": output.raw}
    official = {}
    for s in parts["drafter"].get("statutes") or []:
        section = get_section(s.get("citation", "")) if isinstance(s, dict) else None
        if section:
            official[section["citation"]] = section["text"]
    return {"case_id": case["id"], "log": run_id, "duration_s": duration, "parts": parts,
            "official_text": official, **usage_snapshot()}


def judge_runs(cases: List[Dict], runs: Dict[str, Dict], workers: int = 6) -> Dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    from ..metrics.llm_judge import evaluate_llm_judged

    items = []
    for c in cases:
        r = runs[c["id"]]
        d = r["parts"]["drafter"]
        statutes = [s for s in d.get("statutes") or [] if isinstance(s, dict)]
        if not statutes:
            continue
        items.append({
            "case_id": c["id"], "question": c["scenario"],
            "answer": json.dumps({"summary": d.get("summary"), "statutes": [
                {k: s.get(k) for k in ("citation", "why_relevant")} for s in statutes]}, ensure_ascii=False),
            "claims": [f"{s.get('citation')}: {s.get('why_relevant')}" for s in statutes],
            "contexts": ["FACTS: " + c["scenario"]] + [
                f"{cite}: {text[:6000]}" for cite, text in r["official_text"].items()],
        })
    with ThreadPoolExecutor(workers) as pool:
        scored = list(pool.map(lambda i: evaluate_llm_judged([i]), items))
    good = [s for s in scored if s["n_judged"]]
    if not good:
        return {"n_judged": 0, "judge_errors": len(scored), "faithfulness": None, "answer_relevance": None}
    return {"n_judged": len(good), "judge_errors": len(scored) - len(good),
            "faithfulness": sum(s["faithfulness"] for s in good) / len(good),
            "answer_relevance": sum(s["answer_relevance"] for s in good) / len(good)}


def score(cases: List[Dict], runs: Dict[str, Dict]) -> Dict[str, Any]:
    retrieval, intake, drafter, precedent = [], [], [], []
    for c in cases:
        parts = runs[c["id"]]["parts"]
        top = [s for s in parts["usc"].get("top_statutes") or [] if isinstance(s, dict)]
        retrieval.append({"case_id": c["id"], "expected_statutes": c["expected_statutes"],
                          "retrieved": [normalize_citation(s.get("citation", "")) for s in top]})
        intake.append({"case_id": c["id"], "predicted": parts["intake"], "expected": c})
        drafter.append({"case_id": c["id"], "drafter_output": parts["drafter"],
                        "upstream_top_statutes": top, "official_text": runs[c["id"]]["official_text"]})
        precedent.append({"case_id": c["id"], "precedent_output": parts["precedent"]})
    return {
        "n_cases": len(cases),
        # The USC agent returns 3 to 5 statutes, so ranks beyond 5 do not exist here.
        "retrieval": evaluate_retrieval(retrieval, ks=(1, 3, 5)),
        "intake": evaluate_intake_run(intake),
        "drafter": evaluate_drafter_run(drafter),
        "precedent": evaluate_precedent_run(precedent),
        "cost_latency": aggregate_cost_latency([runs[c["id"]] for c in cases]),
        "per_case": retrieval,
    }


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="heldout", choices=list(DATASETS))
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--workers", type=int, default=3, help="parallel processes (about 1 GB of memory each)")
    ap.add_argument("--resume", help="run folder to continue")
    ap.add_argument("--judge", action="store_true", help="also grade drafts with an LLM")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    if args.mock:
        from .mock_pipeline import run_mock_case
        cases = load_cases("original")
        print(json.dumps(score(cases, {c["id"]: run_mock_case(c) for c in cases}), indent=1, default=str))
        return

    from tools.reliability import llm_model
    cases = load_cases(args.dataset)
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases.split(",")]
    run_dir = Path(args.resume or ROOT / "logs" / f"e2e_{args.dataset}_{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run folder: {run_dir}", flush=True)

    todo = [c for c in cases if not (run_dir / f"{c['id']}.json").exists()]
    errors = {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(run_case, c): c["id"] for c in todo}
        for i, job in enumerate(as_completed(jobs), start=1):
            cid = jobs[job]
            try:
                r = job.result()
                (run_dir / f"{cid}.json").write_text(json.dumps(r, ensure_ascii=False, default=str))
                print(f"[{i}/{len(todo)}] {cid} {r['duration_s']:.0f}s", flush=True)
            except Exception as e:
                errors[cid] = repr(e)[:300]
                print(f"[{i}/{len(todo)}] {cid} FAILED {errors[cid]}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} cases crashed. Re-run with --resume {run_dir} before scoring.")

    runs = {c["id"]: json.loads((run_dir / f"{c['id']}.json").read_text()) for c in cases}
    report = {"model": llm_model(), "date": time.strftime("%Y-%m-%d"), "dataset": args.dataset,
              "parallel_cases": args.workers, **score(cases, runs)}
    if args.judge:
        report["llm_judge"] = judge_runs(cases, runs)
    if args.cases:
        print("subset run: evaluation/results/e2e.json left unchanged")
    else:
        everything = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
        everything = {k: v for k, v in everything.items() if k in DATASETS}
        everything[args.dataset] = report
        OUT_PATH.write_text(json.dumps(everything, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "per_case"}, indent=1))


if __name__ == "__main__":
    main()
