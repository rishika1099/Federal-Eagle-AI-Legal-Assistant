"""Run the Case Intake agent alone and score it.

    python -m evaluation.runners.run_agent_eval                      # all three datasets
    python -m evaluation.runners.run_agent_eval --datasets heldout

The saved predictions (evaluation/results/intake.json) are also the input for
run_retrieval_eval: retrieval is tested on the queries the pipeline really generates,
not on keywords written by whoever wrote the labels.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

from ..metrics.intake import evaluate_intake_run

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evaluation" / "data"
OUT_PATH = ROOT / "evaluation" / "results" / "intake.json"
DATASETS = {
    "original": DATA / "ground_truth.json",   # 8 cases, used while the system was tuned
    "synthetic": DATA / "synthetic.json",     # 29 LLM-written cases, used for development
    "heldout": DATA / "heldout.json",         # 50 cases, never used for tuning
    # Real cases, labeled with the statutes prosecutors cited. Tune on doj_dev only.
    "doj_dev": DATA / "doj.json",
    "doj_test": DATA / "doj.json",
    # Tricky inputs for run_e2e_eval only: local disputes, vague stories, made-up laws, prompt injection.
    "adversarial": DATA / "adversarial.json",
}
SEARCH_SETS = [name for name in DATASETS if name != "adversarial"]  # the sets that have statute labels


def load_cases(name: str) -> List[Dict]:
    cases = json.loads(DATASETS[name].read_text())["cases"]
    if name.startswith("doj_"):
        cases = [c for c in cases if c["split"] == name.removeprefix("doj_")]
    return cases


def real_intake(case: Dict) -> Dict:
    from crew import run_task
    from tasks.case_intake_task import case_intake_task

    try:
        return run_task(case_intake_task, {"user_input": case["scenario"]}, 12)
    except ValueError as e:  # unusable output scores zero; service errors stop the run
        return {"_raw": str(e)}


def main():
    load_dotenv()
    from tools.reliability import llm_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(SEARCH_SETS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    report = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    if report.get("model") != llm_model():
        report = {"model": llm_model(), "summary": {}, "predictions": {}}
    for name in args.datasets.split(","):
        cases = load_cases(name)
        with ThreadPoolExecutor(args.workers) as pool:
            predictions = list(pool.map(real_intake, cases))
        report["predictions"][name] = {c["id"]: p for c, p in zip(cases, predictions)}
        report["summary"][name] = evaluate_intake_run(
            [{"case_id": c["id"], "predicted": p, "expected": c} for c, p in zip(cases, predictions)])
        OUT_PATH.write_text(json.dumps(report, indent=1, ensure_ascii=False))
        print(name, json.dumps(report["summary"][name]))


if __name__ == "__main__":
    main()
