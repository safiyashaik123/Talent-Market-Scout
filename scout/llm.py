"""LLM configuration (Gemini) and a safe wrapper for structured-output calls."""
import time
from typing import Any

from .config import Settings, get_settings
from .errors import ConfigError, LLMOutputError, LLMQuotaError

# Injectable so tests do not really sleep.
_sleep = time.sleep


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


def invoke_structured(runnable: Any, messages: list, retries: int = 2, base_delay: float = 2.0):
    """Call `llm.with_structured_output(Model)` and retry when it fails.

    - Malformed / empty output (parse or validation error): retry, then LLMOutputError.
    - 429 / quota errors: back off exponentially, then LLMQuotaError with a clear message.
    """
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            result = runnable.invoke(messages)
            if result is None:
                raise ValueError("model returned no structured output")
            return result
        except Exception as exc:  # noqa: BLE001 - we classify below
            last_exc = exc
            if attempt < retries:
                _sleep(base_delay * (2**attempt) if _is_quota_error(exc) else 0.5)
    assert last_exc is not None
    if _is_quota_error(last_exc):
        raise LLMQuotaError(
            "The Gemini API rejected the request (rate limit or free-tier quota). "
            "Wait a minute and retry, or set GEMINI_MODEL to a model your quota allows."
        ) from last_exc
    raise LLMOutputError(
        f"The model kept returning invalid structured output ({type(last_exc).__name__})."
    ) from last_exc
