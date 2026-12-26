# agents/legal_precedent_agent.py

from crewai import Agent

from tools.reliability import make_llm
from tools.legal_precedent_search_tool import search_legal_precedents

legal_precedent_agent = Agent(
    role="Precedent Finder",
    goal=(
        "You MUST find federal judicial precedents by actively using the "
        "Legal Precedent Search Tool. You only return an empty list if the tool "
        "returns no usable federal case opinions."
    ),
    backstory=(
        "You are a careful legal research assistant. You do not guess citations or holdings. "
        "If results are weak or unclear, you return an empty list."
    ),
    tools=[search_legal_precedents],
    llm=make_llm(),
    verbose=False,
    allow_delegation=False,
)
