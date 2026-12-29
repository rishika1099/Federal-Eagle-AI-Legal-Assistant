"""Reliability primitives: kill switch, LLM config, rate limiter, Tavily cache.

All four are intentionally small. None of them try to be a real platform; they
exist so the app can fail safely and predictably in a public-ish deployment.

  - is_enabled():               feature flag from FEDERAL_EAGLE_ENABLED.
  - make_llm(), generate_json(): the single place that picks the model.
  - SessionRateLimiter:         per-key call cap with a sliding window.
  - TavilyCache:                sqlite-backed cache so identical queries return
                                identical results (stabilizes precedent agent).
"""
from __future__ import annotations

import json
import os
import queue
import random
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------

def is_enabled() -> bool:
    """Master kill switch. Default ON. Set FEDERAL_EAGLE_ENABLED=false to disable."""
    return os.getenv("FEDERAL_EAGLE_ENABLED", "true").lower() not in ("false", "0", "off")


def disabled_message() -> str:
    return os.getenv(
        "FEDERAL_EAGLE_DISABLED_MESSAGE",
        "Federal Eagle is temporarily disabled. Please try again later.",
    )


# ---------------------------------------------------------------------------
# LLM configuration (one place, used by all agents, the reranker and the judge)
# ---------------------------------------------------------------------------

def llm_model() -> str:
    """'gemini-*' runs on Vertex AI (GOOGLE_CLOUD_PROJECT + application default login);
    anything else is treated as an OpenAI model (OPENAI_API_KEY)."""
    return os.getenv("FEDERAL_EAGLE_MODEL", "gpt-4o-mini")


def judge_model() -> str:
    """The model that grades drafts in the evaluation. Set it to a different family from the pipeline's."""
    return os.getenv("FEDERAL_EAGLE_JUDGE_MODEL", "gpt-5.4-2026-03-05")


REQUEST_TIMEOUT_S = 90  # no request may hang forever; hedged() normally gets an answer long before this


def hedged(work: Callable[[int], Any], backup_after_s: float, copies: int = 4) -> Any:
    """Run `work(0)`; if it has not answered after `backup_after_s`, start `work(1)` and use the first answer.

    Gemini sometimes stalls for a minute or more on one exact prompt, every time it is sent, yet answers in
    seconds when one harmless line is added. So copies must differ: see backup_note(). A copy that fails is
    replaced too, so this is also the retry. `work` must have no side effects.
    """
    answers: "queue.Queue[Tuple[bool, Any]]" = queue.Queue()

    def attempt(copy: int) -> None:
        try:
            answers.put((True, work(copy)))
        except Exception as e:
            answers.put((False, e))

    started = failed = 0
    next_start = time.monotonic()
    while True:
        if started < copies and time.monotonic() >= next_start:
            threading.Thread(target=attempt, args=(started,), daemon=True).start()
            started += 1
            next_start = time.monotonic() + backup_after_s
        try:
            ok, value = answers.get(timeout=max(0.0, next_start - time.monotonic()) if started < copies else None)
        except queue.Empty:
            continue
        if ok:
            return value
        failed += 1
        if failed == copies:
            raise value
        next_start = time.monotonic() + retry_delay(value, failed)


def retry_delay(error: Exception, failures: int) -> float:
    """Seconds to wait after an error. Rate limits (HTTP 429) need much longer than other errors."""
    if "429" in repr(error):
        return 5 * 3 ** (failures - 1) * random.uniform(0.8, 1.2)  # about 5, 15 and 45 seconds
    return 2.0 ** failures


def backup_note(copy: int) -> str:
    """The first request is sent as written. Backups get one extra line so they are not the same prompt."""
    return f"Request {copy + 1}.\n" if copy else ""


def make_llm(max_tokens: int = 8192):
    """CrewAI LLM for the configured model, at temperature 0."""
    from crewai import LLM

    model = llm_model()
    if not model.startswith("gemini"):
        return LLM(model=model, temperature=0, max_tokens=min(max_tokens, 16384))
    from google.genai import types
    return LLM(
        model=f"gemini/{model}",
        temperature=0,
        max_output_tokens=max_tokens,  # includes thinking tokens
        use_vertexai=True,
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
        thinking_config=types.ThinkingConfig(thinking_level="low"),
        client_params={"http_options": types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000)},  # CrewAI sets none
    )


def parse_json(raw: str) -> Any:
    """Parse a model reply. Valid JSON is never touched: statute text contains curly quotes, and
    'repairing' those would corrupt it. Raises json.JSONDecodeError if nothing works."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip(), flags=re.IGNORECASE)
    block = re.search(r"\{.*\}", text, flags=re.DOTALL)
    for candidate in (text, block.group(0) if block else ""):
        for attempt in (candidate, re.sub(r",(\s*[}\]])", r"\1", candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue
    raise json.JSONDecodeError("Could not parse JSON", text, 0)


_GENAI_CLIENT = None


def generate_json(prompt: str, stage: str = "usc_rerank", model: Optional[str] = None,
                  backup_after_s: float = 8) -> Dict[str, Any]:
    """One JSON-mode call outside CrewAI, with backup requests. Records token usage of every answered copy."""
    from tools.observability import record_llm_call

    model = model or llm_model()

    def call(copy: int) -> Dict[str, Any]:
        global _GENAI_CLIENT
        t0 = time.perf_counter()
        text_in = backup_note(copy) + prompt
        if model.startswith("gemini"):
            from google import genai
            from google.genai import types
            if _GENAI_CLIENT is None:
                _GENAI_CLIENT = genai.Client(
                    vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"],
                    location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
                    http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000))
            r = _GENAI_CLIENT.models.generate_content(
                model=model, contents=text_in,
                config=types.GenerateContentConfig(
                    temperature=0, response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(thinking_level="low")))
            text, u = r.text, r.usage_metadata
            used = (u.prompt_token_count or 0, (u.candidates_token_count or 0) + (u.thoughts_token_count or 0))
        else:
            from openai import OpenAI
            # Reasoning models only accept the default temperature.
            extra = {} if model.startswith(("gpt-5", "gpt-6", "o")) else {"temperature": 0}
            r = OpenAI(timeout=2 * REQUEST_TIMEOUT_S).chat.completions.create(
                model=model, response_format={"type": "json_object"}, **extra,
                messages=[{"role": "user", "content": text_in}])
            text, used = r.choices[0].message.content, (r.usage.prompt_tokens, r.usage.completion_tokens)
        record_llm_call(stage, model, *used, time.perf_counter() - t0)
        return parse_json(text)

    return hedged(call, backup_after_s)


# ---------------------------------------------------------------------------
# Per-session rate limiter
# ---------------------------------------------------------------------------

class SessionRateLimiter:
    """Sliding-window counter keyed by session_id. Thread-safe.

    Defaults to 10 requests per 600 seconds. Override via env or constructor.
    """

    def __init__(self, max_calls: Optional[int] = None, window_s: Optional[float] = None):
        self.max_calls = max_calls or int(os.getenv("FEDERAL_EAGLE_MAX_CALLS_PER_SESSION", "10"))
        self.window_s = window_s or float(os.getenv("FEDERAL_EAGLE_RATE_WINDOW_S", "600"))
        self._lock = threading.Lock()
        self._calls: Dict[str, List[float]] = {}

    def check(self, session_id: str) -> Tuple[bool, int, int]:
        """Returns (allowed, remaining, retry_after_seconds_if_blocked)."""
        now = time.time()
        with self._lock:
            history = [t for t in self._calls.get(session_id, []) if (now - t) < self.window_s]
            if len(history) >= self.max_calls:
                oldest = history[0]
                retry_after = int(self.window_s - (now - oldest)) + 1
                self._calls[session_id] = history
                return False, 0, retry_after
            history.append(now)
            self._calls[session_id] = history
            return True, self.max_calls - len(history), 0


# ---------------------------------------------------------------------------
# Tavily cache (precedent stability)
# ---------------------------------------------------------------------------

class TavilyCache:
    """SQLite-backed cache for Tavily search results.

    Tavily's responses can vary call-to-call (ad-hoc ranking, freshness signals,
    region quirks). For the precedent agent we'd rather have stable outputs
    across runs even if that means slightly stale results, so we cache.
    """

    def __init__(self, path: Optional[str] = None, ttl_s: Optional[int] = None):
        default_path = Path(os.getenv("FEDERAL_EAGLE_TAVILY_CACHE", "logs/tavily_cache.sqlite"))
        default_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path or default_path)
        self.ttl_s = ttl_s if ttl_s is not None else int(os.getenv("FEDERAL_EAGLE_TAVILY_TTL_S", str(7 * 24 * 3600)))
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, ts REAL NOT NULL, value TEXT NOT NULL)"
            )

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path)
        try:
            yield c
            c.commit()
        finally:
            c.close()

    @staticmethod
    def _key(query: str, params: Optional[Dict] = None) -> str:
        return json.dumps({"q": (query or "").strip().lower(), "p": params or {}}, sort_keys=True)

    def get(self, query: str, params: Optional[Dict] = None) -> Optional[Any]:
        k = self._key(query, params)
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT ts, value FROM cache WHERE key = ?", (k,)).fetchone()
        if not row:
            return None
        ts, value = row
        if (time.time() - ts) > self.ttl_s:
            return None
        try:
            return json.loads(value)
        except Exception:
            return None

    def set(self, query: str, value: Any, params: Optional[Dict] = None) -> None:
        k = self._key(query, params)
        v = json.dumps(value, default=str)
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO cache(key, ts, value) VALUES(?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET ts=excluded.ts, value=excluded.value",
                (k, time.time(), v),
            )

    def contains(self, text: str) -> bool:
        """Did any stored search result include this exact text (a link, for example)?"""
        with self._lock, self._conn() as conn:
            return conn.execute("SELECT 1 FROM cache WHERE instr(value, ?) LIMIT 1",
                                (json.dumps(text)[1:-1],)).fetchone() is not None

    def memoize(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator that caches `fn(query, **params)`."""
        def wrapped(query: str, **params):
            hit = self.get(query, params)
            if hit is not None:
                return hit
            result = fn(query, **params)
            self.set(query, result, params)
            return result
        return wrapped


# Module-level singleton so all imports share the same cache file.
_GLOBAL_TAVILY_CACHE: Optional[TavilyCache] = None


def get_tavily_cache() -> TavilyCache:
    global _GLOBAL_TAVILY_CACHE
    if _GLOBAL_TAVILY_CACHE is None:
        _GLOBAL_TAVILY_CACHE = TavilyCache()
    return _GLOBAL_TAVILY_CACHE
