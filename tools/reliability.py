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
    )


_GENAI_CLIENT = None


def generate_json(prompt: str, stage: str = "usc_rerank", attempts: int = 3) -> Dict[str, Any]:
    """One JSON-mode call outside CrewAI. Retries, records token usage, raises if all attempts fail."""
    global _GENAI_CLIENT
    from tools.observability import record_llm_call

    model = llm_model()
    for attempt in range(attempts):
        try:
            t0 = time.perf_counter()
            if model.startswith("gemini"):
                from google import genai
                from google.genai import types
                if _GENAI_CLIENT is None:
                    _GENAI_CLIENT = genai.Client(
                        vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"],
                        location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
                        http_options=types.HttpOptions(timeout=60_000))  # ms; without it a stalled call hangs forever
                r = _GENAI_CLIENT.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0, response_mime_type="application/json",
                        thinking_config=types.ThinkingConfig(thinking_level="low")))
                text, u = r.text, r.usage_metadata
                used = (u.prompt_token_count or 0,
                        (u.candidates_token_count or 0) + (u.thoughts_token_count or 0))
            else:
                from openai import OpenAI
                r = OpenAI(timeout=60).chat.completions.create(
                    model=model, temperature=0, response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}])
                text, used = r.choices[0].message.content, (r.usage.prompt_tokens, r.usage.completion_tokens)
            record_llm_call(stage, model, *used, time.perf_counter() - t0)
            return json.loads(text)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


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
