"""Settings read from environment variables / .env (never hard-code keys)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    gemini_model: str
    adzuna_app_id: str
    adzuna_app_key: str
    min_postings: int
    max_broaden_retries: int
    max_clarify_rounds: int
    cache_dir: Path


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
        min_postings=int(os.getenv("MIN_POSTINGS", "20")),
        max_broaden_retries=int(os.getenv("MAX_BROADEN_RETRIES", "2")),
        max_clarify_rounds=int(os.getenv("MAX_CLARIFY_ROUNDS", "2")),
        cache_dir=Path(os.getenv("CACHE_DIR", ".cache")),
    )
