"""Background analysis jobs, so a slow or crashed run never blocks or loses a user's request.

    app -> submit() -> jobs table (SQLite) -> worker process -> progress and result back in the table

  * The app and the worker are separate processes. One worker runs one job at a time.
  * Every finished stage is saved, so when a worker dies the next one continues from there.
  * A job that has had no heartbeat for STALE_S is picked up again, up to MAX_ATTEMPTS times.
  * Finished jobs hold the user's text, so they are deleted after KEEP_S.

Run a worker by hand with `python -m tools.jobs`. The app starts one when none is running.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

DB = Path(os.getenv("FEDERAL_EAGLE_JOBS_DB", "logs/jobs.sqlite"))
WORKERS = int(os.getenv("FEDERAL_EAGLE_WORKERS", "1"))  # about 1 GB of memory each
HEARTBEAT_S = 3
STALE_S = float(os.getenv("FEDERAL_EAGLE_JOB_STALE_S", "30"))
KEEP_S = float(os.getenv("FEDERAL_EAGLE_JOB_KEEP_S", str(24 * 3600)))
MAX_ATTEMPTS = 3
IDLE_EXIT_S = float(os.getenv("FEDERAL_EAGLE_WORKER_IDLE_S", "1800"))


@contextmanager
def _db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, input TEXT, precedents INTEGER, status TEXT, stages TEXT DEFAULT '{}',
            attempts INTEGER DEFAULT 0, error TEXT, created REAL, heartbeat REAL, worker TEXT);
        CREATE TABLE IF NOT EXISTS workers (id TEXT PRIMARY KEY, heartbeat REAL);
        """)
    try:
        yield con
    finally:
        con.close()


# ---------- used by the app ----------

def submit(user_input: str, precedents: bool, run_id: str) -> str:
    """Queue one analysis. The job id is the run id, so the job and its log file share a name."""
    with _db() as db:
        db.execute("DELETE FROM jobs WHERE created < ?", (time.time() - KEEP_S,))
        db.execute("INSERT INTO jobs (id, input, precedents, status, created) VALUES (?,?,?,'queued',?)",
                   (run_id, user_input, int(precedents), time.time()))
    ensure_workers()
    return run_id


def status(job_id: str) -> Optional[Dict[str, Any]]:
    """{'status': queued|running|done|failed, 'stages': {...}, 'ahead': jobs in front, 'error': ...}"""
    with _db() as db:
        row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        ahead = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running') AND created < ?",
                           (row["created"],)).fetchone()[0]
    return {"status": row["status"], "stages": json.loads(row["stages"]), "error": row["error"], "ahead": ahead}


def ensure_workers() -> None:
    with _db() as db:
        alive = db.execute("SELECT COUNT(*) FROM workers WHERE heartbeat > ?", (time.time() - STALE_S,)).fetchone()[0]
    for _ in range(max(0, WORKERS - alive)):
        subprocess.Popen([sys.executable, "-m", "tools.jobs"], cwd=Path(__file__).resolve().parents[1],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


# ---------- used by the worker ----------

def _claim(worker: str) -> Optional[sqlite3.Row]:
    """Take the oldest job that is waiting, or whose worker stopped responding."""
    now = time.time()
    with _db() as db:
        db.execute("BEGIN IMMEDIATE")  # two workers can never take the same job
        db.execute("UPDATE jobs SET status='failed', error='The analysis kept stopping before it finished.' "
                   "WHERE status='running' AND heartbeat < ? AND attempts >= ?", (now - STALE_S, MAX_ATTEMPTS))
        row = db.execute("SELECT * FROM jobs WHERE status='queued' OR (status='running' AND heartbeat < ?) "
                         "ORDER BY created LIMIT 1", (now - STALE_S,)).fetchone()
        if row:
            db.execute("UPDATE jobs SET status='running', attempts=attempts+1, heartbeat=?, worker=? WHERE id=?",
                       (now, worker, row["id"]))
        db.execute("COMMIT")
    return row


def _run(row: sqlite3.Row, worker: str) -> None:
    from crew import analyze
    from tools.observability import get_logger, start_usage_tracking

    log = get_logger(row["id"])
    start_usage_tracking(log)
    stages, lock, started = json.loads(row["stages"]), threading.Lock(), time.time()
    if stages:
        log("request.resumed", {"finished_stages": list(stages)}, "warn")

    def save(name: str, output: Dict) -> None:
        with lock, _db() as db:
            stages[name] = output
            db.execute("UPDATE jobs SET stages=? WHERE id=? AND worker=?",
                       (json.dumps(stages, ensure_ascii=False), row["id"], worker))

    try:
        report = analyze(row["input"], bool(row["precedents"]), stages, save)["drafter"]
        save("report", report)
        outcome = ("done", None)
        log("request.done", {"duration_s": round(time.time() - row["created"], 2),
                             "worker_s": round(time.time() - started, 2),
                             "claim_checks": [s["claim_check"]["status"] for s in report["statutes"]]})
    except Exception as e:
        log("request.failed", {"error": repr(e)[:500]}, "error")
        outcome = ("failed", "The analysis could not be completed. Please try again.")
    with _db() as db:
        db.execute("UPDATE jobs SET status=?, error=? WHERE id=? AND worker=?", (*outcome, row["id"], worker))


def work(idle_exit_s: float = IDLE_EXIT_S) -> None:
    """Worker loop. Exits after a quiet spell so a forgotten worker does not hold memory."""
    worker, current = uuid.uuid4().hex[:8], {"job": None}

    def beat() -> None:
        while True:
            try:
                with _db() as db:
                    db.execute("INSERT INTO workers VALUES (?,?) ON CONFLICT(id) DO UPDATE SET heartbeat=excluded.heartbeat",
                               (worker, time.time()))
                    if current["job"]:
                        db.execute("UPDATE jobs SET heartbeat=? WHERE id=? AND worker=?",
                                   (time.time(), current["job"], worker))
            except sqlite3.Error:
                pass  # a busy database only delays one heartbeat
            time.sleep(HEARTBEAT_S)

    threading.Thread(target=beat, daemon=True).start()
    from tools.usc_sections_search_tool import _vectors
    _vectors()  # load the embedding model before the first job, not during it
    last = time.time()
    while time.time() - last < idle_exit_s:
        row = _claim(worker)
        if row is None:
            time.sleep(0.5)
            continue
        current["job"] = row["id"]
        _run(row, worker)
        current["job"], last = None, time.time()
    with _db() as db:
        db.execute("DELETE FROM workers WHERE id=?", (worker,))


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    work()
