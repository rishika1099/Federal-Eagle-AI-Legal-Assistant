# crew.py
"""The analysis pipeline.

    intake -> statute search -+-> precedents (optional) --------+
                              +-> legal analysis -> claim check +-> one result
                              +-> draft document ---------------+

Every run builds its own agents and tasks, so runs in the same process cannot see each other's data.
Each stage's output is handed to `on_stage` as soon as it exists; pass those outputs back in as `done`
to continue an interrupted run without paying for the finished stages again.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

from crewai import Crew, Task

from tasks.case_intake_task import case_intake_task
from tasks.claim_check import check_explanations
from tasks.legal_drafter_task import document_task, legal_analysis_task
from tasks.legal_precedent_task import legal_precedent_task
from tools.observability import log_event, record_stage
from tools.reliability import backup_note, get_tavily_cache, hedged, parse_json
from tools.usc_sections_search_tool import get_section, search

MAX_STATUTES = 5
STATUTE_TEXT_CHARS = 6000
DISCLAIMER = "Educational information only, not legal advice. Consult a licensed attorney about a real matter."
NO_PRECEDENTS = {"precedents": [], "notes": ["Court precedents were turned off for this analysis."]}


def run_task(task: Task, inputs: Dict[str, str], backup_after_s: float = 20) -> Dict[str, Any]:
    """Run one agent on private copies of the agent and the task. A stalled agent gets a backup."""
    def attempt(copy: int) -> Dict[str, Any]:
        agent = task.agent.copy()
        private = task.model_copy(update={"agent": agent, "description": backup_note(copy) + task.description})
        result = Crew(agents=[agent], tasks=[private], verbose=False).kickoff(inputs=inputs)
        parsed = parse_json(result.raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"{agent.role} did not return a JSON object")
        return parsed

    return hedged(attempt, backup_after_s)


def find_statutes(intake: Dict) -> Dict[str, Any]:
    queries = [q for q in intake.get("search_queries") or [] if isinstance(q, str)]
    facts = intake.get("summary") or ""
    return {"query_used": queries, "top_statutes": search(queries or [facts], facts)[:MAX_STATUTES]}


def find_precedents(inputs: Dict[str, str]) -> Dict[str, Any]:
    """Keep only precedents whose link really came back from the search."""
    found = run_task(legal_precedent_task, inputs)
    real = [p for p in found.get("precedents") or [] if isinstance(p, dict) and p.get("url")
            and get_tavily_cache().contains(p["url"])]
    dropped = len(found.get("precedents") or []) - len(real)
    if dropped:
        log_event("precedent.unsourced_dropped", {"count": dropped}, "warn")
    return {**found, "precedents": real}


def assemble(intake: Dict, usc: Dict, precedent: Dict, analysis: Dict, document: Dict) -> Dict[str, Any]:
    """Build the final report. Citations, titles and excerpts come from the index, never from the model."""
    by_citation = {s.get("citation"): s for s in analysis.get("statutes") or [] if isinstance(s, dict)}
    statutes, elements = [], []
    for source in usc["top_statutes"]:
        written = by_citation.get(source["citation"]) or {}
        checklist = written.get("checklist") or []
        statutes.append({
            **{k: source[k] for k in ("citation", "title", "title_name", "section_title", "excerpt")},
            "fit": written.get("fit", "possible"),
            "why_relevant": written.get("why_relevant", ""),
            "claim_check": written.get("claim_check", {"status": "not_checked"}),
            "elements": [c.get("element", "") for c in checklist],
        })
        elements.append({"citation": source["citation"], "checklist": checklist})
    return {
        "summary": {
            "case_type": intake.get("case_type", "unclear"),
            "primary_issue": intake.get("primary_issue", ""),
            "federal_hook": intake.get("federal_hooks") or [],
            "confidence": analysis.get("confidence", "low"),
            "federal_basis": analysis.get("federal_basis", "possible"),
            "assumptions": analysis.get("assumptions") or [],
        },
        "statutes": statutes,
        "elements_analysis": elements,
        "precedents": (precedent.get("precedents") or [])[:3],
        "precedent_notes": precedent.get("notes") or [],
        "next_steps": document.get("next_steps") or [],
        "clarifying_questions": list(dict.fromkeys(
            (intake.get("missing_info_questions") or []) + (analysis.get("extra_questions") or []))),
        "draft_document": document.get("draft_document") or {"document_type": "", "content": ""},
        "disclaimer": DISCLAIMER,
    }


def analyze(user_input: str, precedents: bool = True, done: Optional[Dict[str, Any]] = None,
            on_stage: Callable[[str, Dict], None] = lambda name, output: None) -> Dict[str, Any]:
    """Returns every stage's output: intake, usc, precedent, analysis, document, drafter (the final report)."""
    done = dict(done or {})

    def stage(name: str, work: Callable[[], Dict], fallback: Optional[Dict] = None) -> Dict[str, Any]:
        if name in done:
            log_event(f"{name}.resumed")
            return done[name]
        started = time.perf_counter()
        try:
            output = work()  # agents and model calls already retry inside, see tools.reliability.hedged
        except Exception as e:
            log_event(f"{name}.failed", {"error": repr(e)[:300]}, "error")
            if fallback is None:
                raise
            output = fallback
        record_stage(name, time.perf_counter() - started, output)
        done[name] = output
        on_stage(name, output)
        return output

    intake = stage("intake", lambda: run_task(case_intake_task, {"user_input": user_input}, 12))
    usc = stage("usc", lambda: find_statutes(intake))
    citations = [s["citation"] for s in usc["top_statutes"]]
    official = {c: (get_section(c) or {}).get("text", "")[:STATUTE_TEXT_CHARS] for c in citations}
    shared = {"user_input": user_input, "intake": json.dumps(
        {k: v for k, v in intake.items() if k != "search_queries"}, ensure_ascii=False)}

    def analysis() -> Dict:
        draft = stage("analysis_draft", lambda: run_task(
            legal_analysis_task, {**shared, "statutes": json.dumps(official, ensure_ascii=False)}))
        return stage("analysis", lambda: check_explanations(user_input, official, draft), fallback=draft)

    with ThreadPoolExecutor(3) as pool:
        found = pool.submit(stage, "precedent", lambda: find_precedents(
            {**shared, "citations": ", ".join(citations)}),
            {"precedents": [], "notes": ["The precedent search failed. Try again later."]}) if precedents else None
        checked = pool.submit(analysis)
        document = pool.submit(stage, "document", lambda: run_task(document_task, {
            **shared, "statutes": "\n".join(f"{s['citation']}: {s['section_title']}" for s in usc["top_statutes"])}))
        parts = {"intake": intake, "usc": usc, "precedent": found.result() if found else NO_PRECEDENTS,
                 "analysis": checked.result(), "document": document.result()}
    parts["drafter"] = assemble(intake, usc, parts["precedent"], parts["analysis"], parts["document"])
    return parts
