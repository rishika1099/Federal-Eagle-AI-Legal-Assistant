"""LLM-judged quality of the final draft (RAGAS-style questions, asked to a model).

Runs on the same model as the pipeline (FEDERAL_EAGLE_MODEL), so treat it as a consistency check:
a model grading its own family's output tends to be lenient. It is not a legal review.
"""
from __future__ import annotations

import json
from statistics import mean
from typing import Dict, List, Sequence


def _ask_json(system: str, user: str) -> dict:
    from tools.reliability import generate_json
    return generate_json(f"{system}\n\n{user}", stage="llm_judge")


# ---------------------------------------------------------------------------
# Faithfulness
# ---------------------------------------------------------------------------

_FAITHFULNESS_SYSTEM = (
    "You are a strict legal evaluator. Each claim says why a statute is relevant to a set of facts. "
    "Decide whether each claim is supported by the FACTS and STATUTE TEXT provided. A claim is "
    "supported only if every factual and legal assertion in it follows from them. If they are "
    "silent on part of it, the claim is NOT supported. "
    "Return JSON: {\"judgments\": [{\"claim\": \"...\", \"supported\": true|false, \"reason\": \"...\"}]}."
)


def judge_faithfulness(claims: Sequence[str], contexts: Sequence[str]) -> Dict[str, float]:
    """Fraction of claims entailed by contexts. Returns {'faithfulness': float, 'n_claims': int}."""
    claims = [c for c in claims if c]
    if not claims:
        return {"faithfulness": 0.0, "n_claims": 0}
    user = (
        "FACTS AND STATUTE TEXT:\n"
        + "\n---\n".join(contexts or ["(none)"])
        + "\n\nCLAIMS TO JUDGE:\n"
        + json.dumps(list(claims))
    )
    parsed = _ask_json(_FAITHFULNESS_SYSTEM, user)
    judgments = (parsed or {}).get("judgments") or []
    if not judgments:
        return {"faithfulness": 0.0, "n_claims": len(claims)}
    supported = sum(1 for j in judgments if j.get("supported") is True)
    return {"faithfulness": supported / len(judgments), "n_claims": len(judgments)}


# ---------------------------------------------------------------------------
# Answer relevance
# ---------------------------------------------------------------------------

_RELEVANCE_SYSTEM = (
    "Rate, on a 0.0 to 1.0 scale, how well the ANSWER addresses the QUESTION. "
    "Ignore whether the answer is legally correct. 1.0 = directly answers. "
    "0.5 = partially on topic. 0.0 = off topic. "
    "Return JSON: {\"relevance\": <float>, \"reason\": \"...\"}."
)


def judge_answer_relevance(question: str, answer: str) -> Dict[str, float]:
    user = f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
    parsed = _ask_json(_RELEVANCE_SYSTEM, user) or {}
    raw = parsed.get("relevance", 0.0)
    try:
        score = max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        score = 0.0
    return {"answer_relevance": score}


# ---------------------------------------------------------------------------
# Aggregation over a list of cases
# ---------------------------------------------------------------------------

def evaluate_llm_judged(runs: List[Dict]) -> Dict[str, float]:
    """runs: [{case_id, question, answer, claims, contexts}]. Judge errors are reported, not scored."""
    faith, rel, errors = [], [], 0
    for r in runs:
        try:
            f = judge_faithfulness(r["claims"], r["contexts"])["faithfulness"]
            a = judge_answer_relevance(r["question"], r["answer"])["answer_relevance"]
        except Exception:
            errors += 1
            continue
        faith.append(f)
        rel.append(a)
    return {
        "n_judged": len(faith),
        "judge_errors": errors,
        "faithfulness": mean(faith) if faith else None,
        "answer_relevance": mean(rel) if rel else None,
    }
