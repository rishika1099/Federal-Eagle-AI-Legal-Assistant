# caselaw_builder.py
"""
Builds the local collection of federal court opinions from Harvard's Caselaw Access Project
(static.case.law, free to reuse): the Supreme Court since 1950 and the federal appeals courts since 2010.

    python caselaw_builder.py             download what is missing (about 2 GB), then build the index
    python caselaw_builder.py --build     only rebuild the index from the files already downloaded

Only opinions that cite the U.S. Code are kept. Concurrences and dissents are left out, so the app can never
quote a losing argument as the court's ruling. The appeals court volumes end in early 2018; the web search covers newer cases.
"""
import argparse
import json
import os
import re
import sqlite3
import time
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

SOURCE = "https://static.case.law"
FOLDER = Path(os.getenv("CASELAW_PATH", "./caselaw"))
INDEX = FOLDER / "caselaw.sqlite3"
FIRST_YEAR = {"us": 1950, "f3d": 2010}  # reporter -> first publication year
MIN_WORDS = 250  # shorter ones are one-line orders
PASSAGE_WORDS, PASSAGE_STEP = 180, 150
MAX_PASSAGES = 1000

# "18 U.S.C. §§ 371, 1343 and 1956(h)": the title, then every section number in the list.
_NUMBER = r"\d+[A-Za-z]{0,3}(?:-\d+[A-Za-z]{0,2})*(?![\w])"
_TITLE = re.compile(r"\b(\d{1,2})\s*U\.\s?S\.\s?C\.(?:\s?A\.)?\s*(?:§+|[Ss]ec(?:tions?|s)?\.?)?\s*(?=\d)")
_SECTION = re.compile(rf"({_NUMBER})((?:\s?\([^)\s]{{1,5}}\))*)")
_NEXT = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+|&\s*)(?:§+\s*)?(?=\d)")
_OTHER_SOURCE = re.compile(r"\s*(?:U\.\s?S\.|F\.|S\.\s?Ct|C\.F\.R|L\.\s?Ed|Fed\.|Stat\.|Cong)")


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(request, timeout=90).read()


def download() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    wanted = [(v["reporter_slug"], v["volume_folder"]) for v in json.loads(_get(f"{SOURCE}/VolumesMetadata.json"))
              if int(v.get("publication_year") or 0) >= FIRST_YEAR.get(v["reporter_slug"], 9999)]

    def fetch(volume) -> Optional[str]:
        path = FOLDER / "{}_{}.zip".format(*volume)
        if path.exists():
            return None
        for wait in (3, 10, 30, 0):
            try:
                part = path.with_suffix(".part")
                part.write_bytes(_get("{}/{}/{}.zip".format(SOURCE, *volume)))
                if not zipfile.is_zipfile(part):
                    raise ValueError("not a zip file")
                part.rename(path)  # so an interrupted download never looks finished
                return None
            except Exception as e:
                error = f"{path.name}: {e!r}"
                time.sleep(wait)
        return error

    with ThreadPoolExecutor(5) as pool:
        failed = [e for e in pool.map(fetch, wanted) if e]
    print(f"{len(wanted) - len(failed)} of {len(wanted)} volumes on disk")
    if failed:
        raise SystemExit("Run it again to retry these:\n" + "\n".join(failed))


def cited_statutes(text: str) -> Dict[str, int]:
    """Every U.S. Code section the opinion cites, with how often it is mentioned (later mentions are often just '§ 1343')."""
    found = set()
    for head in _TITLE.finditer(text):
        section, position = _SECTION.match(text, head.end()), 0
        while section and not (position and _OTHER_SOURCE.match(text, section.end())):  # "§ 552, 480 F.2d 1"
            found.add((head.group(1), section.group(1)))
            position = section.end()
            following = _NEXT.match(text, position)
            section = _SECTION.match(text, following.end()) if following else None
    mentions = Counter(re.findall(rf"(?:§+\s*|[Ss]ection\s+)({_NUMBER})", text))
    return {f"{title} U.S.C. § {number}": max(1, mentions[number]) for title, number in found}


def passages(text: str) -> List[str]:
    words = text.split()
    return [" ".join(words[i:i + PASSAGE_WORDS])
            for i in range(0, max(1, len(words) - (PASSAGE_WORDS - PASSAGE_STEP)), PASSAGE_STEP)][:MAX_PASSAGES]


def read_volume(path: Path) -> List[Dict]:
    kept = []
    with zipfile.ZipFile(path) as volume:
        for name in volume.namelist():
            if not (name.startswith("json/") and name.endswith(".json")):
                continue
            case = json.loads(volume.read(name))
            text = "\n\n".join(o["text"] for o in case["casebody"].get("opinions") or []
                               if not re.search(r"dissent|concur", o.get("type") or "", re.I))
            statutes = cited_statutes(text)
            if not statutes or len(text.split()) < MIN_WORDS:
                continue
            official = next((c["cite"] for c in case["citations"] if c.get("type") == "official"), "")
            kept.append({
                "name": case["name_abbreviation"], "citation": official, "court": case["court"]["name_abbreviation"],
                "year": case["decision_date"][:4], "text": text, "statutes": statutes,
                "importance": ((case.get("analysis") or {}).get("pagerank") or {}).get("percentile") or 0.0,
                "url": "{}/{}/{}/html/{}.html".format(SOURCE, *path.stem.split("_", 1), case["file_name"]),
            })
    return kept


def build() -> None:
    volumes = sorted(FOLDER.glob("*.zip"))
    if not volumes:
        raise SystemExit("No volumes on disk. Run 'python caselaw_builder.py' first.")
    fresh = INDEX.with_suffix(".new")
    fresh.unlink(missing_ok=True)
    db = sqlite3.connect(fresh)
    db.executescript("""
        CREATE TABLE cases (id INTEGER PRIMARY KEY, name TEXT, citation TEXT, court TEXT, year TEXT,
                            url TEXT UNIQUE, importance REAL, text BLOB);
        CREATE TABLE statutes (citation TEXT, case_id INTEGER, mentions INTEGER);
        CREATE VIRTUAL TABLE passages USING fts5(body, content='', tokenize='porter unicode61');
    """)
    count = 0
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as pool:
        for cases in pool.map(read_volume, volumes, chunksize=4):
            for c in cases:
                count += 1
                db.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?)", (
                    count, c["name"], c["citation"], c["court"], c["year"], c["url"], c["importance"],
                    zlib.compress(c["text"].encode())))
                db.executemany("INSERT INTO statutes VALUES (?,?,?)", [(s, count, n) for s, n in c["statutes"].items()])
                # The passage id carries the case and the position, so passages need not be stored twice.
                db.executemany("INSERT INTO passages(rowid, body) VALUES (?,?)", [
                    (count * MAX_PASSAGES + i, p) for i, p in enumerate(passages(c["text"]))])
    db.executescript("CREATE INDEX by_statute ON statutes(citation, mentions DESC); "
                     "INSERT INTO passages(passages) VALUES ('optimize');")
    db.commit()
    db.close()
    fresh.replace(INDEX)
    print(f"{count:,} opinions from {len(volumes)} volumes -> {INDEX} ({INDEX.stat().st_size / 1e6:,.0f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="only rebuild the index from files already on disk")
    if not parser.parse_args().build:
        download()
    build()
