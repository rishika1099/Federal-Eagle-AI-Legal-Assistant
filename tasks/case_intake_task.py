# tasks/case_intake_task.py
from typing import List, Literal

from crewai import Task
from pydantic import BaseModel

from agents.case_intake_agent import case_intake_agent


class IntakeOutput(BaseModel):
    """Enforced by the model API, so a dropped quote or key cannot break the pipeline."""
    case_type: Literal["criminal", "civil", "administrative", "unclear"]
    legal_domain: str
    primary_issue: str
    summary: str
    key_facts: List[str]
    relevant_entities: List[str]
    locations: List[str]
    dates: List[str]
    federal_hooks: List[str]
    missing_info_questions: List[str]
    search_queries: List[str]


case_intake_task = Task(
    agent=case_intake_agent,
    output_pydantic=IntakeOutput,
    description=(
        "Output VALID JSON ONLY (no markdown, no code fences, no extra text).\n"
        "Return exactly the keys listed below. Do not add any other keys.\n\n"
        "User input:\n"
        "{user_input}\n\n"
        "Task: extract facts and classify the issue for downstream statute retrieval.\n"
        "Do NOT give legal advice. Do NOT draft documents. Do NOT cite cases.\n\n"
        "Field rules:\n"
        "- case_type MUST be one of: criminal, civil, administrative, unclear\n"
        "- legal_domain: 1 to 3 words naming the specific area of law. Use the most precise label that fits.\n"
        "- primary_issue: one short sentence (<= 18 words)\n"
        "- summary: 2 to 4 plain-English sentences, neutral tone\n"
        "- key_facts: 5 to 10 short fact strings (no speculation, no advice)\n"
        "- relevant_entities: people/orgs/systems involved (strings). Use generic labels if unknown (e.g., 'Employer', 'Bank')\n"
        "- locations: list of places mentioned; if none, use ['unknown']\n"
        "- dates: list of dates/timeframes mentioned; if none, use ['unknown']\n"
        "- federal_hooks: 1 to 6 short strings explaining why federal law *might* apply.\n"
        "  Each hook MUST be a FACT-SPECIFIC phrase drawn from the user's scenario, not a generic category.\n"
        "  A good hook names the actor or object, what happened, and the federal connection.\n"
        "  BAD (forbidden generic boilerplate, do NOT emit these exact strings):\n"
        "                    'cross-state conduct', 'federal agency involved', 'interstate communications',\n"
        "                    'wire transfers', 'federally insured bank' (alone), 'SSN/identity documents' (alone).\n"
        "  If the only available hook is generic, prefer to leave the list shorter.\n"
        "- missing_info_questions: 0 to 8 questions ONLY if needed to improve accuracy\n\n"
        "- search_queries: 5 to 10 short queries (<= 8 words each) that will work for USC search.\n"
        "  Requirements for search_queries:\n"
        "  (1) Include 1 to 2 statute-anchor queries ONLY when the matching statute is well-known.\n"
        "      The title number must be correct. U.S. Code titles: 1 General Provisions, 2 Congress,\n"
        "      3 President, 4 Flag, 5 Government Organization and Employees, 6 Domestic Security, 7 Agriculture,\n"
        "      8 Aliens and Nationality, 9 Arbitration, 10 Armed Forces, 11 Bankruptcy, 12 Banks and Banking,\n"
        "      13 Census, 14 Coast Guard, 15 Commerce and Trade, 16 Conservation, 17 Copyrights, 18 Crimes,\n"
        "      19 Customs Duties, 20 Education, 21 Food and Drugs, 22 Foreign Relations, 23 Highways,\n"
        "      24 Hospitals, 25 Indians, 26 Internal Revenue Code, 27 Intoxicating Liquors, 28 Judiciary,\n"
        "      29 Labor, 30 Mining, 31 Money and Finance, 32 National Guard, 33 Navigable Waters,\n"
        "      34 Crime Control, 35 Patents, 36 Patriotic Societies, 37 Uniformed Services Pay,\n"
        "      38 Veterans' Benefits, 39 Postal Service, 40 Public Buildings, 41 Public Contracts,\n"
        "      42 Public Health and Welfare, 43 Public Lands, 44 Public Printing, 45 Railroads, 46 Shipping,\n"
        "      47 Telecommunications, 48 Territories, 49 Transportation, 50 War and National Defense,\n"
        "      51 Space Programs, 52 Voting and Elections, 54 National Park Service.\n"
        "      If unsure of the title number, OMIT the statute-anchor query.\n"
        "  (2) Include at least 1 plain-English crime/claim label in the words a statute title would use.\n"
        "  (3) Include at least 1 context phrase tied to the facts.\n"
        "  (4) People often break or rely on several laws at once. After the main issue, add one query for each\n"
        "      SEPARATE thing the facts describe, worded as a statute title would be. Check for: two or more\n"
        "      people acting together (conspiracy, both the general law and any version for that subject);\n"
        "      attempts; moving, hiding or spending the money obtained; using another person's identity or\n"
        "      account; a weapon; lying to officials or on forms; destroying evidence or pressuring witnesses;\n"
        "      for civil matters, retaliation, remedies and the duty that was breached. Skip any the facts\n"
        "      do not show.\n"
        "  Keep queries concrete; avoid vague single words like 'fraud' alone.\n\n"
        "Return JSON with exactly these keys (same order is preferred):\n"
        "case_type, legal_domain, primary_issue, summary, key_facts, relevant_entities, locations, dates,\n"
        "federal_hooks, missing_info_questions, search_queries"
    ),
    expected_output=(
        '{"case_type":"unclear","legal_domain":"string","primary_issue":"string","summary":"string",'
        '"key_facts":["..."],"relevant_entities":["..."],"locations":["unknown"],"dates":["unknown"],'
        '"federal_hooks":["..."],"missing_info_questions":["..."],"search_queries":["..."]}'
    ),
)
