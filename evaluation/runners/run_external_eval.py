"""Score Federal Eagle on two published benchmarks that other people made.

    python -m evaluation.runners.run_external_eval --legalbench test.tsv --firecrawl legal-retrieval-public.jsonl

LegalBench `sara_entailment` (272 questions, CC BY 4.0): given one tax provision and a set of facts, does a
statement follow? This tests the MODEL the app uses, with LegalBench's own prompt, not the app's prompts or search.

Firecrawl legal-retrieval (public rows, CC BY 4.0): questions with a known official source. Only rows whose gold
source is a U.S. Code section are used, because the app searches nothing else. The rows are published encrypted, so
they are decrypted in memory and only row ids and ranks are saved. Court rules are not in the app's index, so those rows are
left out.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Set

from dotenv import load_dotenv

from ..metrics.retrieval import evaluate_run
from .run_agent_eval import real_intake
from .run_retrieval_eval import retrieve

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "external.json"

# LegalBench's base prompt for this task, word for word, plus one line asking for JSON.
SARA_PROMPT = """Determine whether the following statements are entailed under the statute.

Statute:     (v) $79,772, plus 39.6% of the excess over $250,000 if the taxable income is over $250,000.
Description: Alice's taxable income for the year 2017 is $718791. Alice is not married, is not a surviving spouse, and is not a head of household in 2017.
Statement: Alice has to pay $265413 in taxes for the year 2017 under section 1(c)(v).
Answer: Entailment

Statute:         (A) whose spouse died during either of the two years immediately preceding the taxable year, and
Description: Alice and Bob got married on Feb 3rd, 1992. Alice died on July 9th, 2014.
Statement: Section 2(a)(1)(A) applies to Bob in 2015.
Answer: Entailment

Statute:     (iv) $31,172, plus 36% of the excess over $115,000 if the taxable income is over $115,000 but not over $250,000;
Description: Alice's taxable income for the year 2017 is $102268. In 2017, Alice is not married, is not a surviving spouse, and is not a head of household.
Statement: Alice has to pay $27225 in taxes for the year 2017 under section 1(c)(iv).
Answer: Contradiction

Statute:         (A) $300,000 in the case of a joint return or a surviving spouse (as defined in section 2(a)),
Description: In 2016, Alice's income was $567192. Alice is married for the year 2016 under section 7703. Alice does not file a joint return.
Statement: Section 68(b)(1)(A) applies to Alice for 2016.
Answer: Contradiction

Statute: {statute}
Description: {description}
Statement: {question}
Answer:

Reply as JSON: {{"answer": "Entailment"}} or {{"answer": "Contradiction"}}"""

USC_LINKS = (r"/usc/(?:[\d-]+/)?t(\d+)/s([\w-]+)", r"link/uscode/(\d+)/([\w-]+)",
             r"USCODE-\d+-title(\d+)-(?!app)[^/]*?-sec([\w-]+)\.", r"uscode/text/(\d+)/([\w-]+)")


def run_legalbench(path: str, workers: int) -> Dict[str, Any]:
    from tools.reliability import generate_json

    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    def answer(row: Dict) -> str:
        reply = generate_json(SARA_PROMPT.format(**{k: row[k] for k in ("statute", "description", "question")}),
                              stage="legalbench")
        return str(reply.get("answer")) if isinstance(reply, dict) else ""

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(answer, rows))
    right = {label: [a == label for a, r in zip(answers, rows) if r["answer"] == label]
             for label in ("Entailment", "Contradiction")}
    recall = {label: sum(ok) / len(ok) for label, ok in right.items()}
    return {"task": "sara_entailment", "n": len(rows), "correct": sum(map(sum, right.values())),
            "balanced_accuracy": sum(recall.values()) / 2, "accuracy_by_label": recall,
            "wrong_case_ids": [r["case id"] for a, r in zip(answers, rows) if a != r["answer"]]}


def decrypt(row: Dict) -> Dict:
    """The method published on the dataset card."""
    key = hashlib.sha256(row["canary"].encode()).digest()
    data = base64.b64decode(row["encrypted"])
    return {"id": row["id"], **json.loads(bytes(b ^ key[i % len(key)] for i, b in enumerate(data)))}


def gold_sections(row: Dict) -> Set[str]:
    links = [u for q in row["qrels"] if q["category"] == "gold" for u in (q["url"], *q.get("aliases", []))]
    return {f"{title} U.S.C. § {section}" for u in links for p in USC_LINKS for title, section in re.findall(p, u)}


def run_firecrawl(path: str, workers: int) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        rows = [decrypt(json.loads(line)) for line in f]
    cases = [{"id": r["id"], "scenario": r["query"], "gold": gold_sections(r)} for r in rows if gold_sections(r)]
    # Easy questions: the section number is already in the question.
    named = sum(any(re.search(rf"\b{re.escape(g.split('§ ')[1])}\b", c["scenario"]) for g in c["gold"]) for c in cases)

    def search(case: Dict) -> List[str]:
        return retrieve(case, real_intake(case), "full_system")

    with ThreadPoolExecutor(workers) as pool:
        found = list(pool.map(search, cases))
    scores = evaluate_run([{"case_id": c["id"], "retrieved": got, "expected_statutes": {"primary": sorted(c["gold"])}}
                           for c, got in zip(cases, found)], ks=(1, 5))
    ranks = {c["id"]: next((i for i, g in enumerate(got, 1) if g in c["gold"]), None) for c, got in zip(cases, found)}
    return {"n_public_rows": len(rows), "n": len(cases), "questions_naming_the_section": named, "scores": scores, "rank_of_gold": ranks}


def main() -> None:
    load_dotenv()
    from tools.reliability import llm_model

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legalbench", help="data/sara_entailment/test.tsv from huggingface.co/datasets/nguha/legalbench")
    ap.add_argument("--firecrawl", help="dataset/legal-retrieval-public.jsonl from "
                                        "github.com/firecrawl/benchmark-legal-retrieval")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    report = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for name, path, run in (("legalbench", args.legalbench, run_legalbench), ("firecrawl", args.firecrawl, run_firecrawl)):
        if path:
            report[name] = {"model": llm_model(), "date": str(date.today()), **run(path, args.workers)}
            OUT_PATH.write_text(json.dumps(report, indent=1, ensure_ascii=False))
            print(name, json.dumps(report[name])[:1500])


if __name__ == "__main__":
    main()
