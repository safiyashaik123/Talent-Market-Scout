"""Thin Adzuna Jobs API client: retries, exponential backoff, disk cache, normalisation.

Keeping HTTP details here means the LangChain tool and the graph never touch `requests`.
"""
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import requests

from .config import Settings
from .errors import ConfigError
from .schemas import JobPosting

BASE_URL = "https://api.adzuna.com/v1/api/jobs"

# Country codes as I remember them from Adzuna's docs. Verify at developer.adzuna.com.
ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}

CACHE_TTL_SECONDS = 24 * 3600
MAX_DESCRIPTION_CHARS = 1500


class AdzunaError(Exception):
    error_type = "api"


class AdzunaAuthError(AdzunaError):
    error_type = "auth"


class AdzunaRetryableError(AdzunaError):
    error_type = "network"


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        cache_dir: Path | str = ".cache",
        session: Any = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        sleep=time.sleep,
    ):
        if not app_id or not app_key:
            raise ConfigError("ADZUNA_APP_ID / ADZUNA_APP_KEY are missing. Add them to your .env file.")
        self.app_id = app_id
        self.app_key = app_key
        self.cache_dir = Path(cache_dir) / "adzuna"
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "AdzunaClient":
        return cls(settings.adzuna_app_id, settings.adzuna_app_key, cache_dir=settings.cache_dir)

    # ---------- public ----------
    def search(
        self,
        country: str,
        what: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> dict[str, Any]:
        country = country.lower().strip()
        if country not in ADZUNA_COUNTRIES:
            raise AdzunaError(f"Adzuna has no job data for country code '{country}'.")
        params: dict[str, Any] = {
            "results_per_page": min(max(results_per_page, 1), 50),
            "what": what,
            "max_days_old": max_days_old,
            "sort_by": "date",
        }
        if where:
            params["where"] = where

        # The returned dict carries `_request_country`: the normalised country code that was put in the
        # request URL (the cache key includes it too). It is added AFTER the cache write, so cache files
        # keep their original format and older cache entries stay valid.
        cache_key = self._cache_key(country, page, params)
        cached = self._read_cache(cache_key)
        if cached is not None:
            return {**cached, "_request_country": country}

        url = f"{BASE_URL}/{country}/search/{page}"
        data = self._get_with_retry(url, {**params, "app_id": self.app_id, "app_key": self.app_key})
        self._write_cache(cache_key, data)
        return {**data, "_request_country": country}

    # ---------- HTTP with backoff ----------
    def _get_with_retry(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        delay = 1.0
        last: AdzunaError = AdzunaRetryableError("unknown error")
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                # Only the class name: requests' message can contain the URL with our key.
                last = AdzunaRetryableError(f"Adzuna request failed ({type(exc).__name__}).")
            else:
                status = resp.status_code
                if status == 200:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise AdzunaError("Adzuna returned a response that is not valid JSON.") from exc
                if status in (401, 403):
                    raise AdzunaAuthError("Adzuna rejected the API credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY).")
                if status == 429 or status >= 500:
                    last = AdzunaRetryableError(f"Adzuna is rate limiting or unavailable (HTTP {status}).")
                    header = resp.headers.get("Retry-After") if getattr(resp, "headers", None) else None
                    retry_after = float(header) if header and header.isdigit() else None
                else:
                    raise AdzunaError(f"Adzuna returned HTTP {status}: {resp.text[:200]}")
            if attempt < self.max_retries:
                self._sleep((retry_after or delay) + random.uniform(0, 0.25))
                delay *= 2
        raise last

    # ---------- disk cache (protects the free-tier quota while developing) ----------
    def _cache_key(self, country: str, page: int, params: dict[str, Any]) -> str:
        raw = json.dumps([country, page, params], sort_keys=True)  # credentials are NOT in here
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        try:
            if path.exists() and time.time() - path.stat().st_mtime < CACHE_TTL_SECONDS:
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        return None

    def _write_cache(self, key: str, data: dict[str, Any]) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass  # cache is best-effort


def _to_float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def normalize_job(raw: dict[str, Any], source_query: str = "", source_country: str = "") -> dict[str, Any]:
    """Turn one raw Adzuna result into a JobPosting dict (missing fields become empty, never invented).

    `source_country` must come from the request that returned the job, never from the job's location text."""
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    category = raw.get("category") or {}
    predicted = str(raw.get("salary_is_predicted", "0")).strip().lower() in ("1", "true")
    posting = JobPosting(
        id=str(raw.get("id", "")),
        title=str(raw.get("title", "")).strip(),
        company=str(company.get("display_name", "")).strip(),
        location=str(location.get("display_name", "")).strip(),
        description=str(raw.get("description", ""))[:MAX_DESCRIPTION_CHARS],
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        salary_is_predicted=predicted,
        contract_type=str(raw.get("contract_type", "") or ""),
        contract_time=str(raw.get("contract_time", "") or ""),
        category=str(category.get("label", "") or ""),
        created=str(raw.get("created", "") or ""),
        url=str(raw.get("redirect_url", "") or ""),
        source_query=source_query,
        source_country=(source_country or "").strip().lower(),
    )
    return posting.model_dump()
