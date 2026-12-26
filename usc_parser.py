# usc_parser.py
"""
USC XML parser.

Turns the uscode.house.gov USLM XML files in usc/ into one flat JSON file with
one record per operative section. Three details matter for retrieval quality:

  * Section numbers come from the XML `num/@value`, so hyphenated sections such
    as 21 U.S.C. § 360bbb-3a keep their full number instead of collapsing.
  * The chapter is found by walking the real ancestor chain.
  * Sections quoted inside notes (amending acts, not law in force) are skipped,
    as are repealed, omitted, transferred, renumbered and reserved sections.
"""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List

NS = "{http://xml.house.gov/schemas/uslm/1.0}"
DEAD_STATUSES = {"repealed", "omitted", "transferred", "renumbered", "reserved", "vacant"}
SKIP_TAGS = {NS + t for t in ("notes", "note", "sourceCredit", "toc")}
DASHES = re.compile(r"[\u2010-\u2015\u2212]")


def clean_text(text) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def element_text(element) -> str:
    """All text under an element, leaving out notes and source credits."""
    parts = [element.text or ""]
    for child in element:
        if child.tag not in SKIP_TAGS:
            parts.append(element_text(child))
        parts.append(child.tail or "")
    return " ".join(p for p in parts if p)


def heading_of(element) -> str:
    heading = element.find(NS + "heading")
    return clean_text(element_text(heading)) if heading is not None else ""


def parse_usc_file(xml_file: str) -> List[Dict]:
    root = ET.parse(xml_file).getroot()
    parents = {child: parent for parent in root.iter() for child in parent}

    # Root identifiers look like /us/usc/t18, or /us/usc/t18a for an appendix.
    m = re.search(r"/t(\d+)(a?)$", (root.get("identifier") or "").lower())
    if not m:
        print(f"  {Path(xml_file).name}: no title identifier, skipped")
        return []
    title_num, is_appendix = m.group(1), bool(m.group(2))
    code = "U.S.C. App." if is_appendix else "U.S.C."

    title_elem = next((e for e in root.iter() if e.tag in (NS + "title", NS + "appendix")), None)
    title_name = (heading_of(title_elem) if title_elem is not None else "") or f"Title {title_num}"

    sections = []
    for section in root.iter(NS + "section"):
        # Only codified sections carry an identifier; quoted ones do not.
        if not section.get("identifier") or section.get("status") in DEAD_STATUSES:
            continue
        num = section.find(NS + "num")
        value = DASHES.sub("-", clean_text(num.get("value") if num is not None else ""))
        if not value:
            continue

        ancestors = []
        node = parents.get(section)
        while node is not None:
            ancestors.append(node)
            node = parents.get(node)
        chapter = next((a for a in ancestors if a.tag == NS + "chapter"), None)
        chapter_num = chapter.find(NS + "num") if chapter is not None else None

        sections.append({
            "title": title_num + ("A" if is_appendix else ""),
            "title_name": title_name,
            "chapter": chapter_num.get("value", "") if chapter_num is not None else "",
            "chapter_title": heading_of(chapter) if chapter is not None else "",
            "Section": value,
            "section_title": heading_of(section) or "No title",
            "section_desc": clean_text(element_text(section)),
            "citation": f"{title_num} {code} § {value}",
        })
    print(f"  {Path(xml_file).name}: title {title_num}{' App.' if is_appendix else ''}, {len(sections)} sections")
    return sections


def parse_all_usc_files(input_dir: str = "usc", output_file: str = "usc_complete.json") -> List[Dict]:
    xml_files = sorted(Path(input_dir).glob("usc*.xml"))
    if not xml_files:
        raise SystemExit(f"No usc*.xml files in '{input_dir}'. Download them from uscode.house.gov.")

    sections: List[Dict] = []
    for xml_file in xml_files:
        sections.extend(parse_usc_file(str(xml_file)))

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sections, f, indent=1, ensure_ascii=False)

    repeats = sum(n - 1 for n in Counter(s["citation"] for s in sections).values())
    print(f"\n{len(sections)} sections from {len({s['title'] for s in sections})} titles -> {output_file}")
    print(f"With a chapter: {sum(bool(s['chapter_title']) for s in sections)}; repeated citations: {repeats}")
    return sections


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Parse USC XML files into one JSON file")
    ap.add_argument("--input-dir", default="usc")
    ap.add_argument("--output", default="usc_complete.json")
    args = ap.parse_args()
    parse_all_usc_files(args.input_dir, args.output)
