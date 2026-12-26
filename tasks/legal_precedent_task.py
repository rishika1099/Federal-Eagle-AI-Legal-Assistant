# tasks/legal_precedent_task.py
import json
import re
from typing import Any, Tuple

from crewai import Task
from crewai.tasks.task_output import TaskOutput
from agents.legal_precedent_agent import legal_precedent_agent
from tasks.case_intake_task import case_intake_task
from tasks.usc_section_task import usc_section_task
from tools.usc_sections_search_tool import get_section

STATUTE_TEXT_CHARS = 6000


def _parse(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw or "", flags=re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except ValueError:
        return {}


def attach_official_text(output: TaskOutput) -> Tuple[bool, Any]:
    """Add the official text of each retrieved statute for the drafter, which otherwise sees only a
    600-character excerpt and fills in the rest of the law from memory.

    Done after the precedent search so that agent does not pay to read it. No LLM call.
    """
    result = _parse(output.raw) or {"precedents": [], "notes": [output.raw]}
    statutes = _parse(usc_section_task.output.raw if usc_section_task.output else "").get("top_statutes") or []
    sections = [get_section(s.get("citation", "")) for s in statutes if isinstance(s, dict)]
    result["official_text"] = {s["citation"]: s["text"][:STATUTE_TEXT_CHARS] for s in sections if s}
    return True, json.dumps(result, ensure_ascii=False)


legal_precedent_task = Task(
    agent=legal_precedent_agent,
    context=[case_intake_task, usc_section_task],
    guardrail=attach_official_text,
    description=(
        "Return VALID JSON ONLY (double quotes). No markdown, no extra text.\n\n"

        "Goal: Find up to 3 relevant U.S. FEDERAL judicial precedents using the Legal Precedent Search Tool.\n\n"

        "MANDATORY TOOL USE:\n"
        "- You MUST call the Legal Precedent Search Tool at least once.\n"
        "- If you do not call the tool, you must return precedents=[] and explain why in notes.\n\n"

        "INPUTS AVAILABLE:\n"
        "- From intake: primary_issue, key_facts, federal_hooks.\n"
        "- From USC task: top_statutes[].citation (may be empty).\n\n"

        "HOW TO SEARCH (build 2 to 3 queries total):\n"
        "1) Use primary_issue + 1 USC citation (if available).\n"
        "2) Use primary_issue + 'Supreme Court' (if issue is broad/important).\n"
        "3) Optional: use primary_issue + 'circuit opinion CourtListener' to surface non-SCOTUS opinions,\n"
        "   but ONLY when the issue is well-developed at the Circuit level (e.g., drug trafficking,\n"
        "   immigration, employment). For purely SCOTUS-defined doctrines, skip this query.\n\n"

        "Query templates (pick what fits):\n"
        '  - "<primary_issue> <USC citation> Supreme Court"\n'
        '  - "<primary_issue> <USC citation> circuit opinion"\n'
        '  - "<primary_issue> federal case opinion CourtListener"\n'
        '  - "<primary_issue> <USC citation> site:law.cornell.edu/supremecourt/text"\n'
        '  - "<primary_issue> <USC citation> site:law.justia.com/cases"\n\n'

        "SELECTION RULES (STRICT):\n"
        "- Prefer Supreme Court, then Circuit Courts. Tier diversity is a plus but not required.\n"
        "- Only accept results that clearly look like a CASE / OPINION page.\n"
        "  Minimum signal: title/snippet has 'v.' OR a reporter-like string (e.g., 'U.S.', 'S. Ct.', 'F.3d', 'F. Supp.').\n"
        "- Exclude obvious non-opinion materials (briefs, amicus, petitions, dockets, law review articles).\n"
        "- Avoid PDFs unless the URL/title clearly indicates it is the opinion text from a trusted source\n"
        "  (e.g., law.cornell.edu/supct/pdf, CourtListener opinion, cases.justia.com).\n\n"

        "NO-GUESSING RULE (CRITICAL):\n"
        "- Do NOT invent/guess court, year, citation, or holding.\n"
        "- court_year MUST be supported by title/snippet/url; otherwise set \"\".\n"
        "- citation MUST be supported by title/snippet/url; otherwise set \"\".\n"
        "- holding must be 1 conservative sentence:\n"
        "  * If outcome/rule is not explicit in snippet/title: 'Addresses interpretation of <issue> under <statute>.'\n"
        "  * If snippet/title states a clear outcome: summarize in <= 1 sentence.\n\n"

        "DEDUPING:\n"
        "- Deduplicate by case name (case-insensitive). Keep the best/most official-looking source.\n"
        "- Keep <= 3 precedents.\n"
        "- If results are weak/unrelated: precedents=[].\n\n"

        "OUTPUT SCHEMA (exactly these keys; no others):\n"
        "{\n"
        '  \"precedents\": [\n'
        "    {\n"
        '      \"name\": \"string\",\n'
        '      \"court_year\": \"string\",\n'
        '      \"citation\": \"string or empty\",\n'
        '      \"holding\": \"string (<= 1 sentence, conservative)\",\n'
        '      \"relevance\": \"string (<= 1 sentence, tied to user facts)\",\n'
        '      \"url\": \"string or empty\"\n'
        "    }\n"
        "  ],\n"
        '  \"notes\": [\"string\"]\n'
        "}\n\n"

        "NOTES:\n"
        "- If precedents=[] include a short reason (e.g., 'No high-confidence federal case opinion pages found from trusted sources.').\n"
        "- If you included cases but court/year/citation are blank due to limited snippets, say so.\n"
    ),
    expected_output='{"precedents":[],"notes":["No high-confidence federal case opinion pages found from trusted sources for this issue."]}',
)
