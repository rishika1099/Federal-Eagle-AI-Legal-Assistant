# tasks/usc_section_task.py

from crewai import Task
from agents.usc_section_agent import usc_section_agent
from tasks.case_intake_task import case_intake_task

# IMPORTANT:
# - Do NOT import usc_section_task from itself
# - Do NOT reference usc_section_task inside its own context

usc_section_task = Task(
    agent=usc_section_agent,
    context=[case_intake_task],
    description=(
        "Return VALID JSON ONLY. No markdown, no extra text.\n"
        "Return EXACTLY this schema and no extra keys:\n"
        '{ "query_used": [...], "top_statutes": [...] }\n\n'

        "Input: prior task JSON includes search_queries[].\n"
        "Action:\n"
        "- Call the USC Sections Search Tool ONCE. Pass ALL search_queries as the queries list, and the\n"
        "  intake summary as facts. The tool merges and ranks results across every query.\n"
        "- Select the best 3 to 5 statutes and list them best first. Keep the tool's order unless a\n"
        "  lower result clearly fits the facts better.\n\n"

        "Hard rules:\n"
        "- Use ONLY tool-returned metadata/text. Do not invent citations or wording.\n"
        "- excerpt must be copied from the tool's excerpt or matching_passage and <= 600 chars.\n"
        "- why_relevant_hint must be 1 sentence tied to the user facts (no advice).\n\n"

        "Output schema:\n"
        "{\n"
        '  "query_used": ["string", "..."],\n'
        '  "top_statutes": [\n'
        "    {\n"
        '      "citation": "string",\n'
        '      "title": "string",\n'
        '      "title_name": "string",\n'
        '      "chapter": "string or number",\n'
        '      "chapter_title": "string",\n'
        '      "section_number": "string",\n'
        '      "section_title": "string",\n'
        '      "excerpt": "string (<=600 chars)",\n'
        '      "why_relevant_hint": "string (1 sentence)"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    ),
    expected_output=(
        '{"query_used":["..."],'
        '"top_statutes":[{"citation":"...","title":"...","title_name":"...",'
        '"chapter":"...","chapter_title":"...","section_number":"...","section_title":"...",'
        '"excerpt":"...","why_relevant_hint":"..."}]}'
    ),
)
