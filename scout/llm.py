"""LLM configuration (Gemini) and a safe wrapper for structured-output calls."""
import os
import time
from typing import Any

from .config import Settings, get_settings
from .errors import ConfigError, LLMOutputError, LLMQuotaError

# Injectable so tests do not really sleep or depend on the real clock.
_sleep = time.sleep
_monotonic = time.monotonic
_last_call_at = 0.0


def _min_interval() -> float:
    """Seconds to leave between LLM calls (LLM_MIN_INTERVAL_SECONDS in .env; default 0 = no pacing)."""
    try:
        return max(0.0, float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "0")))
    except ValueError:
        return 0.0


def _throttle() -> None:
    """Pace calls so a free-tier requests-per-minute limit is not hit by batched work."""
    global _last_call_at
    interval = _min_interval()
    if interval > 0:
        wait = _last_call_at + interval - _monotonic()
        if wait > 0:
            _sleep(wait)
    _last_call_at = _monotonic()


def get_llm(settings: Settings | None = None):
    """Build the Gemini chat model. Swap this one function to change provider."""
    settings = settings or get_settings()
    if not settings.google_api_key:
        raise ConfigError("GOOGLE_API_KEY is missing. Copy .env.example to .env and add your key.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0,
        max_retries=1,
        timeout=60,
    )


def _is_quota_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text


def invoke_structured(
    runnable: Any, messages: list, retries: int = 2, base_delay: float = 5.0, quota_retries: int = 3
):
    """Call `llm.with_structured_output(Model)` and retry when it fails.

    - Malformed / empty output (parse or validation error): up to `retries` quick retries,
      then LLMOutputError.
    - 429 / quota errors: up to `quota_retries` retries with exponential backoff
      (base_delay, 2x, 4x seconds), then LLMQuotaError with a clear message.
    - Every attempt is paced by LLM_MIN_INTERVAL_SECONDS.
    """
    last_exc: Exception | None = None
    format_failures = 0
    quota_failures = 0
    while True:
        _throttle()
        try:
            result = runnable.invoke(messages)
            if result is None:
                raise ValueError("model returned no structured output")
            return result
        except Exception as exc:  # noqa: BLE001 - we classify below
            last_exc = exc
            if _is_quota_error(exc):
                if quota_failures >= quota_retries:
                    break
                _sleep(base_delay * (2**quota_failures))
                quota_failures += 1
            else:
                if format_failures >= retries:
                    break
                _sleep(0.5)
                format_failures += 1
    assert last_exc is not None
    if _is_quota_error(last_exc):
        raise LLMQuotaError(
            "The Gemini API rejected the request (rate limit or free-tier quota). "
            "Wait a minute and retry, or set GEMINI_MODEL to a model your quota allows."
        ) from last_exc
    raise LLMOutputError(
        f"The model kept returning invalid structured output ({type(last_exc).__name__})."
    ) from last_exc
