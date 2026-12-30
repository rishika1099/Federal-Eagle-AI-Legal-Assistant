# tools/caselaw_search_tool.py
"""
Search over the local court opinions built by caselaw_builder.py. No LLM is used here.

A candidate must cite one of the statutes already found for the matter. Candidates are ordered by three rankings merged
together: how well a passage matches the facts (BM25), how much of the opinion is about the statute, and whether it
discusses what the statute requires.
"""
import re
import sqlite3
import threading
import zlib
from collections import Counter, defaultdict
from typing import Dict, List

from caselaw_builder import INDEX, MAX_PASSAGES, passages
from tools.usc_sections_search_tool import _STOPWORDS

_PASSAGE_HITS = 3000
_RRF_K = 20
_RULING = re.compile(
    r"\bwe (?:therefore |thus |now |accordingly |also |agree|agreed)?\s*(?:hold|held|conclude|affirm|reverse|vacate|reject|find)\b"
    r"|\bis affirmed\b|\bjudgment (?:is|of)\b", re.IGNORECASE)
_local = threading.local()


def available() -> bool:
    return INDEX.exists()


def _db() -> sqlite3.Connection:
    if getattr(_local, "db", None) is None:
        _local.db = sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)
        _local.db.row_factory = sqlite3.Row
    return _local.db


def opinion_text(case_id: int) -> str:
    return zlib.decompress(_db().execute("SELECT text FROM cases WHERE id = ?", (case_id,)).fetchone()["text"]).decode()


def _terms(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in dict.fromkeys(words) if len(t) > 2 and t not in _STOPWORDS]


def _matching(query: str, limit: int):
    """(case_id, passage number) of the best passages for a full-text query, best first."""
    for row in _db().execute("SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank LIMIT ?", (query, limit)):
        yield divmod(row["rowid"], MAX_PASSAGES)


def search_opinions(citations: List[str], facts: str, k: int = 18) -> List[Dict]:
    """The k best opinions that cite at least one of `citations` (best statute first)."""
    tokens = _terms(facts)
    if not citations or not tokens or not available():
        return []

    scores, cited = defaultdict(float), defaultdict(list)
    for position, citation in enumerate(citations):
        rows = _db().execute(
            "SELECT s.case_id FROM statutes s JOIN cases c ON c.id = s.case_id WHERE s.citation = ? "
            "ORDER BY s.mentions * (0.5 + c.importance) DESC", (citation,)).fetchall()
        for rank, row in enumerate(rows, start=1):
            cited[row["case_id"]].append(citation)
            scores[row["case_id"]] += 1.0 / ((_RRF_K + rank) * (1 + position))

    hits = defaultdict(list)
    for case_id, number in _matching(" OR ".join(f'"{t}"' for t in tokens[:60]), _PASSAGE_HITS):
        if case_id in cited:
            hits[case_id].append(number)
    for rank, case_id in enumerate(hits, start=1):  # in order of each case's best passage
        scores[case_id] += 2.0 / (_RRF_K + rank)

    for position, citation in enumerate(citations[:3]):
        section = citation.split("§")[-1].strip()
        about = _matching(f'"{section}" AND (elements OR sufficient OR requires OR prove) AND (hold OR conclude OR affirm)', 300)
        for rank, case_id in enumerate(dict.fromkeys(c for c, _ in about if c in cited), start=1):
            scores[case_id] += 1.0 / ((_RRF_K + rank) * (1 + position))

    out = []
    for case_id in sorted(scores, key=scores.get, reverse=True)[:k]:
        case = _db().execute("SELECT id, name, citation, court, year, url FROM cases WHERE id = ?", (case_id,)).fetchone()
        text = opinion_text(case_id)
        parts = passages(text)
        out.append({**dict(case), "origin": "local", "cites": cited[case_id], "text": text,
                    "passage": f"{parts[(hits[case_id] or [0])[0]][:500]} [...] {ruling_sentence(text)}"})
    return out


def ruling_sentence(text: str) -> str:
    """The sentence in which the court most clearly says what it decides, for the shortlist."""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    best = max(sentences, key=lambda s: len(_RULING.findall(s)) + len(re.findall(
        r"\b(?:sufficien\w+|elements?|requires?|violat\w+|conviction|liable)\b", s)) * bool(_RULING.search(s)), default="")
    return best[:400]


def reading_copy(text: str, facts: str) -> str:
    """The parts of an opinion worth reading: the opening, what matches the facts, the rulings and the end."""
    parts, wanted_terms = passages(text), set(_terms(facts))
    matches = Counter({i: len(wanted_terms & set(_terms(p))) for i, p in enumerate(parts)}).most_common(3)
    rulings = Counter({i: len(_RULING.findall(p)) for i, p in enumerate(parts)}).most_common(4)
    keep = sorted({0, 1, len(parts) - 1, *(i for i, _ in matches + rulings)} & set(range(len(parts))))
    return "\n[...]\n".join(parts[i] for i in keep)
