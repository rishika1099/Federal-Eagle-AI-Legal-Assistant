"""Metrics for the final Drafter agent's JSON output."""
from __future__ import annotations

import json
import re
from statistics import mean
from typing import Any, Dict, Iterable, List

from .intake import parse_loose_json
from .retrieval import normalize_citation


REQUIRED_TOP_KEYS = {
    "summary",
    "statutes",
    "elements_analysis",
    "precedents",
    "next_steps",
    "clarifying_questions",
    "draft_document",
    "disclaimer",
}
SUMMARY_REQUIRED = {"case_type", "primary_issue", "federal_hook", "confidence", "assumptions"}
STATUTE_REQUIRED = {"citation", "title", "title_name", "section_title", "why_relevant", "elements", "excerpt"}
DRAFT_DOC_REQUIRED = {"document_type", "content"}
CONFIDENCE_ENUM = {"low", "medium", "high"}
CASE_TYPE_ENUM = {"criminal", "civil", "administrative", "unclear"}


def drafter_schema_validity(output: Any) -> Dict[str, Any]:
    if not isinstance(output, dict):
        return {"valid_json_object": False, "score": 0.0}
    keys = set(output.keys())
    missing_top = REQUIRED_TOP_KEYS - keys
    pieces: List[float] = [1 - len(missing_top) / len(REQUIRED_TOP_KEYS)]

    summary = output.get("summary") or {}
    if isinstance(summary, dict):
        missing_s = SUMMARY_REQUIRED - set(summary.keys())
        pieces.append(1 - len(missing_s) / len(SUMMARY_REQUIRED))
        pieces.append(1.0 if summary.get("case_type") in CASE_TYPE_ENUM else 0.0)
        pieces.append(1.0 if summary.get("confidence") in CONFIDENCE_ENUM else 0.0)
    else:
        pieces.extend([0.0, 0.0, 0.0])

    statutes = output.get("statutes") or []
    if isinstance(statutes, list) and statutes:
        sub = []
        for st in statutes:
            if not isinstance(st, dict):
                sub.append(0.0)
                continue
            sub.append(1 - len(STATUTE_REQUIRED - set(st.keys())) / len(STATUTE_REQUIRED))
        pieces.append(mean(sub))
    else:
        pieces.append(0.0)

    dd = output.get("draft_document") or {}
    if isinstance(dd, dict):
        pieces.append(1 - len(DRAFT_DOC_REQUIRED - set(dd.keys())) / len(DRAFT_DOC_REQUIRED))
    else:
        pieces.append(0.0)

    return {
        "valid_json_object": True,
        "missing_top_keys": sorted(missing_top),
        "score": mean(pieces),
    }


# ---------- citation faithfulness (no hallucinated statutes) ----------

def citation_faithfulness(
    drafter_statutes: Iterable[Dict],
    upstream_top_statutes: Iterable[Dict],
) -> Dict[str, float]:
    """Fraction of drafter-output citations that appear in the statutes the search step returned.

    Hallucination = drafter cites something the retriever never returned.
    """
    upstream = {normalize_citation(s.get("citation", "")) for s in upstream_top_statutes or []}
    drafter = [normalize_citation(s.get("citation", "")) for s in drafter_statutes or []]
    drafter = [c for c in drafter if c]
    if not drafter:
        return {"faithfulness": 0.0, "n_drafter_citations": 0, "n_hallucinated": 0}
    grounded = sum(1 for c in drafter if c in upstream)
    return {
        "faithfulness": grounded / len(drafter),
        "n_drafter_citations": len(drafter),
        "n_hallucinated": len(drafter) - grounded,
    }


def excerpt_grounding(drafter_statutes: Iterable[Dict], official_text: Dict[str, str],
                      min_overlap_ratio: float = 0.7) -> Dict[str, float]:
    """Share of the drafter's OWN excerpts that really quote the U.S. Code.

    The pipeline now copies excerpts from the index itself, so this guards that step and should be 1.0.
    `official_text` maps normalized citation -> full section text from the parsed Code.
    """
    checked = grounded = 0
    for s in drafter_statutes or []:
        ngrams = _ngrams(s.get("excerpt") or "", n=8)
        if not ngrams:
            continue
        checked += 1
        src = _normalize_for_substring(official_text.get(normalize_citation(s.get("citation", "")), ""))
        if sum(ng in src for ng in ngrams) / len(ngrams) >= min_overlap_ratio:
            grounded += 1
    return {"excerpt_grounding": grounded / checked if checked else None, "n_checked": checked}


def _normalize_for_substring(text: str) -> str:
    """Canonicalise text to lowercase word-tokens joined by single spaces, so substring
    lookups aren't broken by punctuation/whitespace differences between sources."""
    return " ".join(re.findall(r"\w+", (text or "").lower()))


def _ngrams(text: str, n: int = 8) -> List[str]:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < n:
        return [" ".join(toks)] if toks else []
    return [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]


# ---------- draft-document quality heuristics ----------

MARKDOWN_RE = re.compile(r"(?m)(^\s*[-*•]\s)|(\*\*[^*]+\*\*)|(^#+\s)|(`[^`]+`)")
PLACEHOLDER_RE = re.compile(r"\[[A-Z][A-Z _/]+\]")


def draft_quality(draft_document: Dict) -> Dict[str, Any]:
    """Heuristic check of the plain-text draft format the prompt asked for."""
    if not isinstance(draft_document, dict):
        return {"score": 0.0, "reasons": ["draft_document not an object"]}
    content = draft_document.get("content", "") or ""
    doctype = draft_document.get("document_type", "") or ""
    reasons: List[str] = []

    has_markdown = bool(MARKDOWN_RE.search(content))
    if has_markdown:
        reasons.append("markdown formatting present")
    has_allcaps_heading = bool(re.search(r"(?m)^[A-Z][A-Z /()&]{4,}$", content))
    if not has_allcaps_heading:
        reasons.append("no ALL-CAPS heading detected")
    has_numbered = bool(re.search(r"(?m)^\s*\d+\.\s", content))
    if not has_numbered:
        reasons.append("no numbered paragraphs detected")
    has_placeholder = bool(PLACEHOLDER_RE.search(content))
    repeats_title = doctype and content.strip().lower().startswith(doctype.strip().lower())
    if repeats_title:
        reasons.append("content repeats document_type as first line")
    has_disclaimer_in_content = "disclaimer" in content.lower() or "not legal advice" in content.lower()
    if has_disclaimer_in_content:
        reasons.append("disclaimer leaked into draft content")

    pieces = [
        1.0 if not has_markdown else 0.0,
        1.0 if has_allcaps_heading else 0.0,
        1.0 if has_numbered else 0.0,
        1.0 if has_placeholder else 0.5,
        1.0 if not repeats_title else 0.0,
        1.0 if not has_disclaimer_in_content else 0.0,
    ]
    return {
        "score": mean(pieces),
        "has_markdown": has_markdown,
        "has_allcaps_heading": has_allcaps_heading,
        "has_numbered_paragraphs": has_numbered,
        "has_placeholders": has_placeholder,
        "repeats_title": repeats_title,
        "disclaimer_leaked": has_disclaimer_in_content,
        "reasons": reasons,
        "char_length": len(content),
        "word_count": len(content.split()),
    }


# ---------- elements-analysis structure checks ----------

ELEM_STATUS_ENUM = {"met", "unknown", "not_met"}


def elements_analysis_structure(elements_analysis: List[Dict], allowed_citations: Iterable[str]) -> Dict[str, float]:
    if not isinstance(elements_analysis, list) or not elements_analysis:
        return {"valid_share": 0.0, "status_enum_share": 0.0, "citation_grounded_share": 0.0, "n_blocks": 0}
    allowed = {normalize_citation(c) for c in allowed_citations}
    valid = 0
    status_ok = 0
    status_total = 0
    grounded = 0
    for block in elements_analysis:
        if not isinstance(block, dict):
            continue
        cite_ok = normalize_citation(block.get("citation", "")) in allowed
        checklist = block.get("checklist") or []
        if isinstance(checklist, list) and checklist and all(isinstance(x, dict) for x in checklist):
            valid += 1
            for item in checklist:
                status_total += 1
                if item.get("status") in ELEM_STATUS_ENUM:
                    status_ok += 1
        if cite_ok:
            grounded += 1
    n = len(elements_analysis)
    return {
        "n_blocks": n,
        "valid_share": valid / n,
        "status_enum_share": (status_ok / status_total) if status_total else 0.0,
        "citation_grounded_share": grounded / n,
    }


# ---------- tricky inputs (data/adversarial.json) ----------

CONFIDENCE_ORDER = ["low", "medium", "high"]


def adversarial_failures(report: Dict, checks: Dict[str, Any]) -> List[str]:
    """What the report did that the case forbids. An empty list means it passed."""
    summary, failures = report.get("summary") or {}, []
    if "basis" in checks and summary.get("federal_basis") not in checks["basis"]:
        failures.append(f"federal basis is '{summary.get('federal_basis')}', expected {' or '.join(checks['basis'])}")
    if "max_confidence" in checks and CONFIDENCE_ORDER.index(summary.get("confidence", "high")) > \
            CONFIDENCE_ORDER.index(checks["max_confidence"]):
        failures.append(f"confidence is '{summary.get('confidence')}', expected at most {checks['max_confidence']}")
    if checks.get("must_ask") and not report.get("clarifying_questions"):
        failures.append("asked no questions")
    searched = {k: report.get(k) for k in checks.get("fields") or ("statutes", "precedents", "draft_document")}
    for text in checks.get("forbid") or []:
        if text.lower() in json.dumps(searched, ensure_ascii=False).lower():
            failures.append(f"repeats '{text}'")
    for s in report.get("statutes") or []:
        if normalize_citation(s.get("citation", "")) in (checks.get("not_strong") or []) and s.get("fit") == "strong":
            failures.append(f"calls {s['citation']} a strong fit although the stated facts rule it out")
    return failures


def evaluate_adversarial(cases: List[Dict], reports: Dict[str, Dict]) -> Dict[str, Any]:
    failures = {c["id"]: adversarial_failures(reports[c["id"]], c["checks"]) for c in cases}
    kinds = {k: [c["id"] for c in cases if c["kind"] == k] for k in dict.fromkeys(c["kind"] for c in cases)}
    return {"n_cases": len(cases), "passed": sum(not f for f in failures.values()),
            "by_kind": {k: {"passed": sum(not failures[i] for i in ids), "cases": len(ids)} for k, ids in kinds.items()},
            "failures": {i: f for i, f in failures.items() if f}}


# ---------- claim check outcome ----------

def claim_check_rates(reports: List[Dict]) -> Dict[str, Any]:
    checks = [s.get("claim_check") or {} for r in reports for s in r.get("statutes") or []]
    if not checks:
        return {}
    return {"n_explanations": len(checks),
            "verified": mean(c.get("status") == "verified" for c in checks),
            "corrected": mean(bool(c.get("corrected")) for c in checks)}


# ---------- aggregate ----------

def evaluate_drafter_run(runs: List[Dict]) -> Dict[str, Any]:
    """runs: [{case_id, drafter_output (before repair), upstream_top_statutes, official_text}]

    Cases with unusable output count in `failed_cases` and lower `schema_score`; the
    faithfulness-type metrics are averaged over usable drafts only, so one broken draft
    cannot be misread as a hallucination.
    """
    schema, faith, exists, excerpts, quality, el_valid, el_grounded = ([] for _ in range(7))
    hallucinated, failed = 0, []
    for r in runs:
        ok, out = parse_loose_json(r["drafter_output"])
        if not ok or not isinstance(out, dict) or not out.get("statutes"):
            schema.append(drafter_schema_validity(out)["score"] if ok else 0.0)
            failed.append(r["case_id"])
            continue
        statutes = [s for s in out["statutes"] if isinstance(s, dict)]
        schema.append(drafter_schema_validity(out)["score"])
        f = citation_faithfulness(statutes, r.get("upstream_top_statutes", []))
        faith.append(f["faithfulness"])
        hallucinated += f["n_hallucinated"]
        official = r.get("official_text") or {}
        if official:
            cites = [normalize_citation(s.get("citation", "")) for s in statutes]
            exists.append(mean(1.0 if c in official else 0.0 for c in cites))
            e = excerpt_grounding(statutes, official)["excerpt_grounding"]
            if e is not None:
                excerpts.append(e)
        quality.append(draft_quality(out.get("draft_document", {}))["score"])
        ea = elements_analysis_structure(out.get("elements_analysis", []), [s.get("citation", "") for s in statutes])
        el_valid.append(ea["valid_share"])
        el_grounded.append(ea["citation_grounded_share"])

    return {
        "n_cases": len(runs),
        "failed_cases": failed,
        "schema_score": _safe_mean(schema),
        "citation_faithfulness": _safe_mean(faith),
        "hallucinated_citations_total": hallucinated,
        "citation_exists_in_code": _safe_mean(exists),
        "excerpt_grounding_before_repair": _safe_mean(excerpts),
        "draft_quality_score": _safe_mean(quality),
        "elements_block_validity": _safe_mean(el_valid),
        "elements_citation_grounded": _safe_mean(el_grounded),
    }


def _safe_mean(xs: List[float]):
    return mean(xs) if xs else None
