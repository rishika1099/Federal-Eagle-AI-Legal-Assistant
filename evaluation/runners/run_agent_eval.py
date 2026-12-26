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

from ..metrics.intake import evaluate_intake_run, parse_loose_json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evaluation" / "data"
OUT_PATH = ROOT / "evaluation" / "results" / "intake.json"
DATASETS = {
    "original": DATA / "ground_truth.json",   # 8 cases, used while the system was tuned
    "synthetic": DATA / "synthetic.json",     # 29 LLM-written cases, used for development
    "heldout": DATA / "heldout.json",         # 50 cases, never used for tuning
}


def load_cases(name: str) -> List[Dict]:
    return json.loads(DATASETS[name].read_text())["cases"]


def real_intake(case: Dict) -> Dict:
    from crewai import Crew
    from agents.case_intake_agent import case_intake_agent
    from tasks.case_intake_task import case_intake_task

    # Copies keep parallel runs from sharing task state.
    agent = case_intake_agent.copy()
    task = case_intake_task.model_copy(update={"agent": agent})
    result = Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"user_input": case["scenario"]})
    ok, parsed = parse_loose_json(result.raw)
    return parsed if ok else {"_raw": result.raw}


def main():
    load_dotenv()
    from tools.reliability import llm_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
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
