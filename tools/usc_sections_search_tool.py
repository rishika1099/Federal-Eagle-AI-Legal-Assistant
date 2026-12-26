# tools/usc_sections_search_tool.py
"""
U.S. Code retrieval.

  every query -> semantic search (MiniLM chunks) + BM25 (FTS5 chunks) + exact citation lookup
              -> reciprocal rank fusion across ALL queries, at section level
              -> LLM rerank of the fused candidates (optional)

There are no hard-coded query -> statute answers anywhere in this path.
"""
import json
import os
import re
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

_PERSIST_DIR = os.getenv("PERSIST_DIRECTORY_PATH", "./chroma_db")
_COLLECTION = os.getenv("USC_COLLECTION_NAME", "usc_complete")
_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_TOP_K = int(os.getenv("USC_SEARCH_TOP_K", "8"))
_POOL = int(os.getenv("USC_RERANK_POOL", "40"))
_CHUNKS_PER_QUERY = 80
_RRF_K = 60

# Section numbers can be hyphenated: 2000e-2, 1320a-7b, 360bbb-3a.
CITATION_RE = re.compile(
    r"(\d+)\s*U\.?\s*S\.?\s*C\.?(\s*App\.?)?\s*(?:§+|sec(?:tion)?\.?|s\.)?\s*"
    r"(\d+[A-Za-z]*(?:-\d+[A-Za-z]*)*)",
    re.IGNORECASE,
)
_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_STOPWORDS = set(
    "a about after all also an and any are as at be been before but by can could did do does each for "
    "from get got had has have he her him his how i if in into is it its me my no not of on or our out "
    "over said she so than that the their them then there they this to told two under up us was we were "
    "what when which while who will with would you your".split()
)

_lock = threading.Lock()
_model = None
_collection = None
_local = threading.local()


def normalize_citation(citation: str) -> str:
    """'42 USC 2000e-2(a)' -> '42 U.S.C. § 2000e-2'. Unparseable input is returned stripped."""
    m = CITATION_RE.search(_DASHES.sub("-", citation or ""))
    if not m:
        return (citation or "").strip()
    return f"{m.group(1)} {'U.S.C. App.' if m.group(2) else 'U.S.C.'} § {m.group(3)}"


# ---------- index access ----------

def _db() -> sqlite3.Connection:
    if getattr(_local, "db", None) is None:
        path = Path(_PERSIST_DIR) / "usc_text.sqlite3"
        if not path.exists():
            raise FileNotFoundError(
                f"USC index not found at '{path}'. Run 'python usc_parser.py' and then "
                "'python usc_vectordb_builder.py'."
            )
        _local.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        _local.db.row_factory = sqlite3.Row
    return _local.db


def _vectors():
    global _model, _collection
    with _lock:
        if _collection is None:
            import chromadb
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(_EMBED_MODEL, device="cpu")
            _collection = chromadb.PersistentClient(path=_PERSIST_DIR).get_collection(
                _COLLECTION, embedding_function=None)
    return _model, _collection


def get_section(citation: str) -> Optional[Dict]:
    """Official text and metadata for one citation, or None if it is not in the Code."""
    row = _db().execute(
        "SELECT * FROM sections WHERE citation = ?", (normalize_citation(citation),)).fetchone()
    return dict(row) if row else None


# ---------- the three rankers: each returns [(section_id, chunk_id), ...] best first ----------

def _first_per_section(pairs) -> List[tuple]:
    seen, out = set(), []
    for section_id, chunk_id in pairs:
        if section_id not in seen:
            seen.add(section_id)
            out.append((section_id, chunk_id))
    return out


def semantic_ranking(query: str) -> List[tuple]:
    model, collection = _vectors()
    with _lock:  # concurrent encode() calls can crash the process
        vector = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
    res = collection.query(query_embeddings=[vector], n_results=_CHUNKS_PER_QUERY, include=["metadatas"])
    return _first_per_section(
        (md["section_id"], int(cid)) for cid, md in zip(res["ids"][0], res["metadatas"][0]))


def bm25_ranking(query: str) -> List[tuple]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2 and t not in _STOPWORDS]
    if not tokens:
        return []
    match = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens))
    rows = _db().execute(
        "SELECT rowid, (SELECT section_id FROM chunks WHERE id = chunks_fts.rowid) AS sid "
        "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts, 3.0, 1.0) LIMIT ?",
        (match, _CHUNKS_PER_QUERY)).fetchall()
    return _first_per_section((r["sid"], r["rowid"]) for r in rows)


def citation_ranking(query: str) -> List[tuple]:
    out = []
    for m in CITATION_RE.finditer(_DASHES.sub("-", query)):
        row = _db().execute(
            "SELECT s.id, (SELECT MIN(id) FROM chunks WHERE section_id = s.id) AS cid FROM sections s "
            "WHERE citation = ?", (normalize_citation(m.group(0)),)).fetchone()
        if row:
            out.append((row["id"], row["cid"]))
    return out


RANKERS = {"semantic": semantic_ranking, "bm25": bm25_ranking, "citation": citation_ranking}


# ---------- fusion, rerank, public search ----------

def fuse(queries: List[str], rankers=tuple(RANKERS)) -> List[tuple]:
    """Reciprocal rank fusion over every (query, ranker) pair."""
    scores, best_chunk = defaultdict(float), {}
    for query in queries:
        for name in rankers:
            for rank, (sid, cid) in enumerate(RANKERS[name](query), start=1):
                gain = 1.0 / (_RRF_K + rank)
                scores[sid] += gain
                if gain > best_chunk.get(sid, (0.0, None))[0]:
                    best_chunk[sid] = (gain, cid)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [(sid, best_chunk[sid][1]) for sid in ranked]


def _to_result(section_id: int, chunk_id: int) -> Dict:
    s = _db().execute("SELECT * FROM sections WHERE id = ?", (section_id,)).fetchone()
    passage = _db().execute("SELECT body FROM chunks WHERE id = ?", (chunk_id,)).fetchone()["body"]
    return {
        "citation": s["citation"],
        "title": s["title"],
        "title_name": s["title_name"],
        "chapter": s["chapter"],
        "chapter_title": s["chapter_title"],
        "section_number": s["section"],
        "section_title": s["section_title"],
        "excerpt": s["text"][:600],
        "matching_passage": passage,
    }


_RERANK_PROMPT = """You rank sections of the U.S. Code by how directly they govern a fact pattern.

FACTS AND SEARCH PHRASES:
{facts}

CANDIDATE SECTIONS:
{candidates}

Rank the {k} most applicable candidates, best first. Put the section that creates the main offense,
prohibition or right for these facts first, then closely related offenses, penalties and remedies.
Rank by what the section does, not by shared words. Prefer generally applicable law over sections
limited to a program, agency or place that the facts do not mention.
Return JSON only: {{"ranking": [candidate numbers]}}"""


def rerank(results: List[Dict], facts: str, k: int) -> List[Dict]:
    """LLM listwise rerank. It can only reorder candidates, never add a citation."""
    from tools.reliability import generate_json

    listing = "\n".join(
        f"[{i}] {r['citation']} | {r['section_title']} | {r['title_name']}, {r['chapter_title']} | "
        f"{r['matching_passage'][:350]}"
        for i, r in enumerate(results, start=1))
    reply = generate_json(_RERANK_PROMPT.format(facts=facts, candidates=listing, k=k))
    order = []
    for n in reply.get("ranking", []):
        if isinstance(n, int) and 1 <= n <= len(results) and n - 1 not in order:
            order.append(n - 1)
    order += [i for i in range(len(results)) if i not in order]
    return [results[i] for i in order]


def search(queries: List[str], facts: str = "", k: int = _TOP_K, use_rerank: Optional[bool] = None) -> List[Dict]:
    """Retrieve the k best sections for a set of queries about one matter."""
    queries = [q.strip() for q in queries if q and q.strip()]
    if not queries:
        return []
    if use_rerank is None:
        use_rerank = os.getenv("USC_RERANK", "true").lower() == "true"
    pool = [_to_result(sid, cid) for sid, cid in fuse(queries)[: max(k, _POOL)]]
    if use_rerank:
        try:
            pool = rerank(pool, "\n".join(filter(None, [facts, *queries])), k)
        except Exception as e:  # a failed rerank must not take retrieval down
            from tools.observability import log_event
            log_event("retrieval.rerank_failed", payload={"error": str(e)[:300]}, level="warn")
    return pool[:k]


@tool("USC Sections Search Tool")
def search_usc_sections(queries: List[str], facts: str = "") -> str:
    """Search the full U.S. Code. Pass ALL search queries for the matter in one call as a list, plus a
    2-4 sentence plain-English summary of the facts. Results from every query are merged and ranked
    together. Returns a JSON list of sections, best first, with the official text excerpt."""
    if isinstance(queries, str):
        queries = [queries]
    return json.dumps(search(queries, facts), ensure_ascii=False)


# ---------- drafter post-processing ----------

def repair_drafter_excerpts(drafter_output: Dict) -> Dict:
    """Replace each drafted statute excerpt with the official text, looked up by citation.

    `__verified__` is False, and the excerpt is cleared, when the citation is not in the Code.
    """
    if not isinstance(drafter_output, dict) or not isinstance(drafter_output.get("statutes"), list):
        return drafter_output
    for statute in drafter_output["statutes"]:
        if not isinstance(statute, dict):
            continue
        source = get_section(statute.get("citation", ""))
        statute["__verified__"] = source is not None
        statute["excerpt"] = source["text"][:600] if source else ""
    return drafter_output
