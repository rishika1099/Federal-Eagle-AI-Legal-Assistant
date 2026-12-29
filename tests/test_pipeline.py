"""Checks that need no API keys and no index:  python -m pytest tests -q"""
import io
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

import crew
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
            "Precedent Finder": {"precedents": [], "notes": []},
            "Legal Analyst": {"federal_basis": "clear", "confidence": "low", "statutes": []},
            "Document Drafter": {"next_steps": ["x"], "draft_document": {"document_type": "m", "content": "c"}},
        }[task.agent.role]

    monkeypatch.setattr(crew, "run_task", fake_agent)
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
    assert "Precedent Finder" not in pipeline
    working = crew.run_task

    def broken(task, inputs, *_):
        if task.agent.role == "Precedent Finder":
            raise RuntimeError("search is down")
        return working(task, inputs)

    monkeypatch.setattr(crew, "run_task", broken)
    assert "failed" in crew.analyze("case")["drafter"]["precedent_notes"][0]


def test_precedent_without_a_real_source_is_dropped(pipeline, monkeypatch, tmp_path):
    cache = reliability.TavilyCache(path=str(tmp_path / "cache.sqlite"))
    cache.set("q", [{"url": "https://www.courtlistener.com/opinion/1/real/"}])
    monkeypatch.setattr(crew, "get_tavily_cache", lambda: cache)
    monkeypatch.setattr(crew, "run_task", lambda task, inputs: {"notes": [], "precedents": [
        {"name": "Real", "url": "https://www.courtlistener.com/opinion/1/real/"},
        {"name": "Invented", "url": "https://www.courtlistener.com/opinion/2/invented/"},
        {"name": "No link", "url": ""}]})
    assert [p["name"] for p in crew.find_precedents({})["precedents"]] == ["Real"]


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
