"""Cost and latency from MEASURED usage.

Token counts come from the provider's usage metadata on every call (prompt, tool output and
thinking tokens included), collected by tools/observability.py. Stage times are the wall-clock
time between CrewAI's task-started and task-completed events. Nothing here is estimated.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean, median
from typing import Any, Dict, List

# USD per 1M tokens. Gemini: Vertex AI standard tier, global endpoint, read 2026-12-26.
# 3.8 Flash is introductory pricing that Google lists as ending 2026-12-31 (then 1.50 / 7.50).
PRICING = {
    "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
    "gemini-3.8-flash": {"prompt": 0.75, "completion": 3.75},
    "gemini-3.5-flash-lite": {"prompt": 0.30, "completion": 2.50},
}


def call_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rate = PRICING[model.split("/")[-1]]  # unknown model: fail loudly rather than report $0
    return (prompt_tokens * rate["prompt"] + completion_tokens * rate["completion"]) / 1_000_000


def aggregate_cost_latency(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """runs: [{case_id, duration_s, calls: [{stage, model, prompt_tokens, completion_tokens}], task_seconds}]"""
    if not runs:
        return {}
    cost, stage_cost, stage_s = [], defaultdict(float), defaultdict(list)
    prompt = completion = 0
    for r in runs:
        case_cost = 0.0
        for c in r["calls"]:
            usd = call_cost(c["model"], c["prompt_tokens"], c["completion_tokens"])
            case_cost += usd
            stage_cost[c["stage"]] += usd
            prompt += c["prompt_tokens"]
            completion += c["completion_tokens"]
        cost.append(case_cost)
        for stage, s in r["task_seconds"].items():
            stage_s[stage].append(s)
    n, seconds = len(runs), [r["duration_s"] for r in runs]
    return {
        "n_cases": n,
        "duration_s": {"mean": mean(seconds), "median": median(seconds), "max": max(seconds)},
        "cost_usd": {"mean": mean(cost), "max": max(cost), "total": sum(cost)},
        "tokens_per_case": {"prompt": prompt / n, "completion": completion / n},
        "llm_calls_per_case": sum(len(r["calls"]) for r in runs) / n,
        "per_stage_duration_s_mean": {k: mean(v) for k, v in stage_s.items()},
        "per_stage_cost_usd_mean": {k: v / n for k, v in stage_cost.items()},
    }
