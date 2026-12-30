"""Checks that need no API keys and no index:  python -m pytest tests -q"""
import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

import caselaw_builder
import crew
import tasks.legal_precedent_task as precedents
import tools.jobs as jobs
import tools.observability as observability
import tools.reliability as reliability
import usc_parser
from tasks.claim_check import quote_found
from tools.reliability import parse_json


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """The real pipeline and job queue, with the agents and the search replaced by stand-ins."""
    called = []

    def fake_agent(task, inputs, *_):
        called.append(task.agent.role)
        return {
            "Case Intake": {"case_type": "criminal", "primary_issue": inputs["user_input"], "summary": "s",
                            "search_queries": ["q"], "federal_hooks": []},
            "Legal Analyst": {"federal_basis": "clear", "confidence": "low", "statutes": []},
            "Document Drafter": {"next_steps": ["x"], "draft_document": {"document_type": "m", "content": "c"}},
        }[task.agent.role]

    monkeypatch.setattr(crew, "run_task", fake_agent)
    monkeypatch.setattr(crew, "find_precedents", lambda *_: called.append("Precedents") or {"precedents": [], "notes": []})
    monkeypatch.setattr(crew, "find_statutes", lambda intake: {"query_used": [], "top_statutes": []})
    monkeypatch.setattr(jobs, "DB", tmp_path / "jobs.sqlite")
    monkeypatch.setattr(jobs, "ensure_workers", lambda: None)
    monkeypatch.setattr(observability, "_LOG_DIR", tmp_path)
    return called


def kill_worker_of(job_id, **columns):
    with jobs._db() as db:
        for name, value in {"heartbeat": 0, **columns}.items():
            db.execute(f"UPDATE jobs SET {name}=? WHERE id=?", (value, job_id))


def test_quotes_must_be_exact():
    law = "Whoever knowingly transfers, possesses, or uses, without lawful authority, a means of identification"
    assert quote_found("Knowingly  transfers, possesses", law)
    assert not quote_found("knowingly transfers ... without lawful authority", law)
    assert not quote_found("or uses", law)  # too short to prove anything


def test_stalled_request_is_overtaken_by_its_backup():
    calls = []

    def work(copy):
        calls.append(reliability.backup_note(copy))
        time.sleep(5 if copy == 0 else 0)
        return copy

    started = time.time()
    assert reliability.hedged(work, backup_after_s=0.1) == 1
    assert calls[0] == "" and calls[1] != ""  # the backup must not be the same prompt
    assert time.time() - started < 1


def test_failed_request_is_retried_then_reported(monkeypatch):
    calls = []

    def fails(copy):
        calls.append(1)
        raise RuntimeError("no")

    assert reliability.retry_delay(RuntimeError("429 RESOURCE_EXHAUSTED"), 2) > 10  # rate limits wait longer
    monkeypatch.setattr(reliability, "retry_delay", lambda error, failures: 0)
    with pytest.raises(RuntimeError):
        reliability.hedged(fails, backup_after_s=1)
    assert len(calls) == 4


def test_json_parser_keeps_curly_quotes():
    assert parse_json('{"a":"\u201chi\u201d"}') == {"a": "\u201chi\u201d"}
    assert parse_json('```json\n{"a":1,}\n```') == {"a": 1}


def test_crashed_job_resumes_from_the_last_finished_stage(pipeline):
    jobs.submit("case", True, "job")
    jobs._claim("worker that dies")
    done = {"intake": {"primary_issue": "case", "search_queries": ["q"]}, "usc": {"top_statutes": []}}
    kill_worker_of("job", stages=json.dumps(done))
    jobs._run(jobs._claim("second worker"), "second worker")
    assert jobs.status("job")["status"] == "done"
    assert "Case Intake" not in pipeline


def test_job_that_keeps_crashing_is_given_up(pipeline):
    jobs.submit("case", True, "job")
    for _ in range(jobs.MAX_ATTEMPTS):
        assert jobs._claim("w")["id"] == "job"
        kill_worker_of("job")
    assert jobs._claim("w") is None
    assert jobs.status("job")["status"] == "failed"


def test_replaced_worker_cannot_overwrite_the_job(pipeline):
    jobs.submit("case", True, "job")
    old = jobs._claim("old")
    kill_worker_of("job")
    jobs._claim("new")
    jobs._run(old, "old")
    assert jobs.status("job")["status"] == "running"


def test_two_workers_never_take_the_same_job(pipeline):
    for i in range(30):
        jobs.submit(str(i), True, f"job{i}")
    taken = []

    def take(name):
        while job := jobs._claim(name):
            taken.append(job["id"])

    threads = [threading.Thread(target=take, args=(f"w{i}",)) for i in range(4)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert len(taken) == len(set(taken)) == 30


def test_simultaneous_users_never_see_each_other(pipeline):
    with ThreadPoolExecutor(8) as pool:
        reports = list(pool.map(lambda i: crew.analyze(f"user {i}"), range(24)))
    assert [r["drafter"]["summary"]["primary_issue"] for r in reports] == [f"user {i}" for i in range(24)]


def test_precedents_can_be_skipped_and_can_fail(pipeline, monkeypatch):
    crew.analyze("case", precedents=False)
    assert "Precedents" not in pipeline

    def broken(*_):
        raise RuntimeError("search is down")

    monkeypatch.setattr(crew, "find_precedents", broken)
    assert "failed" in crew.analyze("case")["drafter"]["precedent_notes"][0]


def test_precedent_needs_a_quote_that_is_in_the_source(monkeypatch):
    hit = {"origin": "web", "citation": "", "court": "", "year": "", "cites": [], "url": "https://x/opinion/1/", "passage": "",
           "text": "We hold that the buyer lied on the federal form about who would own the gun."}
    monkeypatch.setattr(precedents, "_candidates", lambda *_: ([
        {**hit, "name": n} for n in ("U.S. v. Real", "Misquoted", "Off topic", "U.S. v. Ann Real, 844 F.3d 1024")], True))

    def model(prompt, stage):
        if "COURT DECISIONS FOUND" in prompt:
            return {"picks": [1, 2, 3, 4, 4, 99]}
        quote = "we hold that no crime took place" if "Misquoted" in prompt else "the buyer lied on the federal form"
        return {"fit": "none" if "Off topic" in prompt else "direct", "holding": "h", "relevance": "r", "quote": quote}

    monkeypatch.setattr(reliability, "generate_json", model)
    assert [p["name"] for p in precedents.find_precedents("story", {"primary_issue": "guns"}, [])["precedents"]] == ["U.S. v. Real"]


def test_report_says_when_the_web_search_was_down(monkeypatch):
    def down(query):
        raise RuntimeError("usage limit")

    monkeypatch.setattr(precedents, "search_precedents_cached", down)
    monkeypatch.setattr(precedents.local, "search_opinions", lambda *_: [])
    assert "web search was not available" in precedents.find_precedents("s", {}, ["18 U.S.C. § 1"])["notes"][-1]


def test_opinion_index_reads_citation_lists_and_leaves_out_dissents(tmp_path):
    cites = caselaw_builder.cited_statutes(
        "18 U.S.C. §§ 371, 1343 and 1956(h); see § 1343. 42 U. S. C. § 2000e-2(a). 5 U.S.C. § 552, 480 F.2d 1")
    assert set(cites) == {"18 U.S.C. § 371", "18 U.S.C. § 1343", "18 U.S.C. § 1956", "42 U.S.C. § 2000e-2", "5 U.S.C. § 552"}
    case = {"name_abbreviation": "A v. B", "citations": [{"type": "official", "cite": "1 F.3d 1"}], "file_name": "0001-01",
            "court": {"name_abbreviation": "1st Cir."}, "decision_date": "2015-01-01", "casebody": {"opinions": [
                {"type": "majority", "text": "We affirm under 18 U.S.C. § 1343. " * 60},
                {"type": "dissent", "text": "I would reverse."}]}}
    with zipfile.ZipFile(tmp_path / "f3d_1.zip", "w") as z:
        z.writestr("json/0001-01.json", json.dumps(case))
    [kept] = caselaw_builder.read_volume(tmp_path / "f3d_1.zip")
    assert "reverse" not in kept["text"] and kept["url"].endswith("/f3d/1/html/0001-01.html")


def release(names):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name in names:
            z.writestr(name, "<docPublicationName>Online@9-9</docPublicationName>")
    return data.getvalue()


def test_law_update_refuses_partial_downloads_and_unsafe_paths(tmp_path):
    folder = tmp_path / "usc"
    folder.mkdir()
    titles = [f"usc{i:02}.xml" for i in range(1, 55)]
    for name in titles:
        (folder / name).write_text("old")
    with pytest.raises(RuntimeError):
        usc_parser.install_release(release(titles[:3]), str(folder))
    assert (folder / "usc01.xml").read_text() == "old"
    usc_parser.install_release(release(titles + ["../../evil.xml"]), str(folder))
    assert usc_parser.local_release(str(folder)) == "9-9"
    assert not list(tmp_path.rglob("evil.xml"))
