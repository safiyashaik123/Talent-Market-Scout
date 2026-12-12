"""Remove duplicate postings (same job returned by several title searches or reposted)."""
import re
from typing import Any


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def posting_key(p: dict[str, Any]) -> str:
    """Two postings with the same title + company + location are treated as one job."""
    return "|".join([_norm(p.get("title", "")), _norm(p.get("company", "")), _norm(p.get("location", ""))])


def dedupe_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    unique: list[dict[str, Any]] = []
    for p in postings:
        pid = str(p.get("id", ""))
        key = posting_key(p)
        if (pid and pid in seen_ids) or key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        unique.append(p)
    return unique
