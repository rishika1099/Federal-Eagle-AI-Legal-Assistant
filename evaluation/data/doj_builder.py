"""Build data/doj.json: real federal cases, labeled with the statutes prosecutors cited.

    python -m evaluation.data.doj_builder --n 200

Source: Department of Justice press releases (public API, public domain). A release is used when it
cites one to four U.S. Code sections. Those citations are the labels. The model then rewrites the
story as plain facts with names, charges and citations removed, so the answer is not in the question.
Known limits: criminal and fraud cases only, and a release may not cite every statute that applies.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

API = "https://www.justice.gov/api/v1/press_releases.json"
OUT = Path(__file__).with_name("doj.json")
CITE = re.compile(r"(?:Title )?\b(\d{1,2}),? ?(?:U\.\s?S\.\s?C(?:ode)?\.?|USC|United States Code),? ?"
                  r"(?:§+|Sections?|Secs?\.)? ?(\d+[A-Za-z]{0,2}(?:-\d+[a-z]?)?)")
# Sentencing, procedure, forfeiture and general definitions: cited in releases but not what the conduct violates.
NOT_CONDUCT = re.compile(r"^(18 U\.S\.C\. § (2|3\d{3}|4\d{3}|981|982|983)|28 U\.S\.C\. .*|21 U\.S\.C\. § (802|812|853|851))$")
PROMPT = """Rewrite this Justice Department press release as 3 to 6 plain sentences saying only what people did,
as a member of the public might describe the situation to a lawyer.
Rules:
- Keep concrete facts: actions, objects, amounts, places, dates, methods, who was harmed.
- Replace every personal and company name with a role (a man, a contractor, a bank).
- Do NOT name any crime, charge, statute, law, legal conclusion, plea, sentence, penalty or agency programme name.
  Say "lied on a loan form", not "committed bank fraud".
- Do not add anything that is not in the release.
If the release covers several unrelated cases, or gives too little detail about what happened, set usable to false.
Return JSON: {"usable": true|false, "facts": "..."}

RELEASE:
"""


def fetch(page: int) -> list:
    url = f"{API}?pagesize=50&page={page}&sort=date&direction=DESC&fields=uuid,title,date,body"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
        return json.load(urllib.request.urlopen(request, timeout=40)).get("results", [])
    except Exception as e:
        print(f"page {page} skipped: {e!r}"[:120])
        return []


def candidate(release: dict) -> dict | None:
    from tools.usc_sections_search_tool import get_section

    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", release.get("body") or ""))).strip()
    cites = list(dict.fromkeys(f"{t} U.S.C. § {s}" for t, s in CITE.findall(text)))
    conduct = [c for c in cites if not NOT_CONDUCT.match(c)]
    if not 1 <= len(conduct) <= 4 or not 700 <= len(text) <= 9000:
        return None
    if not all(get_section(c) for c in conduct):
        return None
    return {"uuid": release["uuid"], "date": int(release["date"]), "text": text, "statutes": conduct}


def rewrite(item: dict) -> dict | None:
    from tools.reliability import generate_json

    try:
        reply = generate_json(PROMPT + item["text"], stage="doj_rewrite")
    except Exception as e:
        print(f"rewrite failed: {e!r}"[:120])
        return None
    facts = (reply.get("facts") or "").strip()
    if reply.get("usable") is not True or len(facts) < 150 or CITE.search(facts):
        return None
    return {"scenario": facts, "expected_statutes": {"primary": item["statutes"], "secondary": []},
            # The web address often contains a name, so link by the release id instead.
            "source_url": f"{API.removesuffix('.json')}/{item['uuid']}.json", "source_date": item["date"]}


def drop_near_duplicates(cases: list, threshold: float = 0.85) -> list:
    """One event often gets two releases (indictment, then sentencing). Keep one of each pair, and
    never keep a test case whose twin is in the development half."""
    from tools.usc_sections_search_tool import _vectors

    vectors = _vectors()[0].encode([c["scenario"] for c in cases], normalize_embeddings=True, show_progress_bar=False)
    kept: list = []
    for i in sorted(range(len(cases)), key=lambda i: (cases[i]["split"] == "test", i)):
        if all(float(vectors[i] @ vectors[j]) < threshold for j in kept):
            kept.append(i)
    return [cases[i] for i in sorted(kept)]


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--pages", type=int, default=140, help="random pages of 50 releases to scan")
    args = ap.parse_args()
    rng = random.Random(20261229)
    with ThreadPoolExecutor(6) as pool:
        releases = [r for page in pool.map(fetch, rng.sample(range(5500), args.pages)) for r in page]
    items = {c["text"][:200]: c for c in map(candidate, releases) if c}
    items = list(items.values())
    print(f"{len(releases)} releases scanned, {len(items)} cite 1 to 4 conduct statutes")
    rng.shuffle(items)
    with ThreadPoolExecutor(10) as pool:
        cases = [c for c in pool.map(rewrite, items[: int(args.n * 1.6)]) if c][: args.n]
    for i, case in enumerate(cases, 1):
        case["id"] = f"doj_{i:03d}"
        case["split"] = "dev" if i % 2 else "test"
    cases = drop_near_duplicates(cases)
    OUT.write_text(json.dumps({"cases": cases}, indent=1, ensure_ascii=False))
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
