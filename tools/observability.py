"""Structured JSON logging for Federal Eagle.

One log file per run, written under logs/. Each line is a self-contained JSON
event with timestamp, run_id, stage, level, and an arbitrary payload. Designed
so you can grep/jq/ship to a log aggregator without parsing prose.

Usage:
    from tools.observability import get_logger, log_event, new_run

    run_id = new_run(label="streamlit_session_abc")
    log = get_logger(run_id)
    log("intake.start", payload={"user_input_len": len(user_input)})
    log("intake.done", payload={"duration_s": 1.2, "tokens_in": 420, "tokens_out": 180})

Event-name convention: '<stage>.<verb>' (e.g. 'crew.start', 'usc.tool_call',
'precedent.cache_hit', 'safety.block', 'drafter.repair', 'error').
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

_LOG_DIR = Path(os.getenv("FEDERAL_EAGLE_LOG_DIR", "logs"))
_VERBOSE_TO_STDERR = os.getenv("FEDERAL_EAGLE_LOG_STDERR", "false").lower() == "true"


def _ensure_log_dir() -> Path:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    return _LOG_DIR


def new_run(label: Optional[str] = None) -> str:
    """Allocate a new run_id and open the log file. Returns the run_id."""
    _ensure_log_dir()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{uuid.uuid4().hex[:8]}"
    path = _LOG_DIR / f"{run_id}.jsonl"
    # Open + write a header event so the file exists even if nothing else logs.
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "event": "run.start",
            "label": label,
            "pid": os.getpid(),
            "python": sys.version.split()[0],
        }) + "\n")
    return run_id


def get_logger(run_id: str) -> Callable[..., None]:
    """Return a `log(event, payload=None, level='info')` callable bound to run_id."""
    path = _LOG_DIR / f"{run_id}.jsonl"

    def log(event: str, payload: Optional[Dict[str, Any]] = None, level: str = "info") -> None:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "event": event,
            "level": level,
            "payload": payload or {},
        }
        try:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            # Logging must never crash the request.
            pass
        if _VERBOSE_TO_STDERR or level in ("error", "warn"):
            try:
                sys.stderr.write(json.dumps(rec, default=str) + "\n")
            except Exception:
                pass

    return log


# Convenience for code paths that don't have a run_id yet.
_global_run: Optional[str] = None


def _global_log_path() -> Path:
    global _global_run
    if _global_run is None:
        _global_run = new_run(label="global")
    return _LOG_DIR / f"{_global_run}.jsonl"


def log_event(event: str, payload: Optional[Dict[str, Any]] = None, level: str = "info") -> None:
    """Log to the current run, or to a shared file when no run is being tracked."""
    if _usage_log:
        _usage_log(event, payload, level)
        return
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "run_id": _global_run or "_pre_run",
        "event": event,
        "level": level,
        "payload": payload or {},
    }
    try:
        with _global_log_path().open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass


class StageTimer:
    """Tiny context manager that logs '<stage>.start' + '<stage>.done' with duration."""

    def __init__(self, log: Callable[..., None], stage: str, payload: Optional[Dict] = None):
        self._log = log
        self._stage = stage
        self._payload = payload or {}
        self._t0: Optional[float] = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        self._log(f"{self._stage}.start", payload=self._payload)
        return self

    def __exit__(self, exc_type, exc, tb):
        dur = (time.perf_counter() - self._t0) if self._t0 else 0.0
        if exc_type is not None:
            self._log(
                f"{self._stage}.error",
                payload={**self._payload, "duration_s": dur, "error_type": exc_type.__name__, "error": str(exc)},
                level="error",
            )
        else:
            self._log(f"{self._stage}.done", payload={**self._payload, "duration_s": dur})


# ---------------------------------------------------------------------------
# Measured LLM usage: real token counts and wall-clock time per stage
# ---------------------------------------------------------------------------

_ROLE_TO_STAGE = {
    "Case Intake": "intake",
    "Precedent Finder": "precedent",
    "Legal Analyst": "analysis_draft",
    "Document Drafter": "document",
}
_usage: list = []
_task_times: Dict[str, float] = {}
_usage_log: Optional[Callable[..., None]] = None
_listening = False


def record_llm_call(stage: str, model: str, prompt: int, completion: int, duration_s: float = 0.0) -> None:
    rec = {"stage": stage, "model": model, "prompt_tokens": prompt, "completion_tokens": completion,
           "duration_s": round(duration_s, 3)}
    _usage.append(rec)
    if _usage_log:
        _usage_log("llm.call", payload=rec)


def record_stage(stage: str, duration_s: float, output: Any = None) -> None:
    """One pipeline stage finished. Goes to the run's log and to usage_snapshot()."""
    _task_times[stage] = duration_s
    if _usage_log:
        _usage_log(f"{stage}.done", payload={"duration_s": round(duration_s, 3),
                                             "output": json.dumps(output, ensure_ascii=False, default=str)[:20000]})


def start_usage_tracking(log: Optional[Callable[..., None]] = None) -> None:
    """Reset counters and listen to CrewAI's event bus. Tracks one crew run at a time."""
    global _listening, _usage_log
    _usage.clear()
    _task_times.clear()
    _usage_log = log
    if _listening:
        return
    from crewai.events import crewai_event_bus
    from crewai.events.types.llm_events import LLMCallCompletedEvent
    from crewai.events.types.tool_usage_events import ToolUsageFinishedEvent

    def stage_of(role) -> str:
        return _ROLE_TO_STAGE.get((role or "").strip(), (role or "unknown").strip())

    @crewai_event_bus.on(LLMCallCompletedEvent)
    def _on_llm(source, event):
        u = event.usage or {}
        record_llm_call(stage_of(event.agent_role), event.model or "",
                        u.get("prompt_tokens") or u.get("prompt_token_count") or 0,
                        u.get("completion_tokens") or 0)

    @crewai_event_bus.on(ToolUsageFinishedEvent)
    def _on_tool(source, event):
        if _usage_log:
            _usage_log("tool.call", payload={"tool": event.tool_name, "args": event.tool_args,
                                             "output_chars": len(str(event.output))})

    _listening = True


def monitor(days: float = 7.0) -> Dict[str, Any]:
    """Health summary of recent app runs, read from the log files."""
    from evaluation.metrics.cost_latency import call_cost

    cutoff = time.time() - days * 86400
    runs, stages, problems = [], {}, {}
    for path in _LOG_DIR.glob("*.jsonl"):
        if path.stat().st_mtime < cutoff:
            continue
        run = {"cost": 0.0, "seconds": None, "app": False, "checks": []}
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            event, p = e.get("event", ""), e.get("payload") or {}
            if event == "run.start":
                run["app"] = str(e.get("label") or "").startswith("app_")
            elif event == "llm.call":
                try:
                    run["cost"] += call_cost(p["model"], p["prompt_tokens"], p["completion_tokens"])
                except KeyError:
                    problems["model without a price"] = problems.get("model without a price", 0) + 1
            elif event == "request.done":
                run["seconds"], run["checks"] = p.get("duration_s"), p.get("claim_checks") or []
            elif event.endswith(".done") and p.get("duration_s") is not None:
                run.setdefault("stages", []).append((event[:-5], p["duration_s"]))
            if run["app"] and e.get("level") in ("warn", "error"):
                problems[event] = problems.get(event, 0) + 1
        if run["app"]:
            runs.append(run)
            for name, seconds in run.get("stages", []):
                stages.setdefault(name, []).append(seconds)
    finished = sorted(r["seconds"] for r in runs if r["seconds"] is not None)
    checks = [c for r in runs for c in r["checks"]]

    def at(values, share):
        return round(sorted(values)[min(len(values) - 1, int(share * len(values)))], 1) if values else None

    return {
        "days": days, "runs": len(runs), "finished": len(finished), "unfinished_or_failed": len(runs) - len(finished),
        "seconds": {"median": at(finished, 0.5), "p95": at(finished, 0.95)},
        "cost_usd": {"total": round(sum(r["cost"] for r in runs), 3),
                     "per_run": round(sum(r["cost"] for r in runs) / len(runs), 4) if runs else None},
        "stage_seconds_median": {k: at(v, 0.5) for k, v in stages.items()},
        "explanations_verified": round(checks.count("verified") / len(checks), 3) if checks else None,
        "warnings_and_errors": problems,
    }


def usage_snapshot() -> Dict[str, Any]:
    """{'calls': [...], 'task_seconds': {stage: seconds}} since start_usage_tracking()."""
    try:
        from crewai.events import crewai_event_bus
        crewai_event_bus.flush()
    except Exception:
        time.sleep(0.5)
    return {"calls": list(_usage), "task_seconds": dict(_task_times)}


if __name__ == "__main__":
    # python -m tools.observability [days]
    print(json.dumps(monitor(float(sys.argv[1]) if len(sys.argv) > 1 else 7.0), indent=1))
