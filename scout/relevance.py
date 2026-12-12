"""Relevance filtering: which fetched postings actually belong to the requested role?

Design goals (and why):
  * Not aggressive. Clear matches are kept by rules, clearly unrelated postings are dropped by rules,
    and only the ambiguous middle goes to the LLM. When the LLM is unsure or unavailable we KEEP.
  * Few LLM calls. Only unique borderline titles are sent, up to BATCH_SIZE per call, and verdicts are
    reused across retry rounds (in graph state) and across runs (on-disk cache).
  * Traceable. Postings are never modified or deleted. Every exclusion is recorded with a reason.

Evidence used, in order:
  1. Title contains a requested title variant as a phrase      -> include
  2. Title has every core word of a variant, but not as a phrase -> borderline (LLM)
     ("Data & Business Analyst" is fine, "Data Entry Analyst" is not: rules cannot tell them apart)
  3. Title shares SOME words with a variant                      -> borderline (LLM)
  4. No title overlap, but the description mentions a variant    -> borderline (LLM)
  5. No title overlap and no description evidence                -> exclude
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from .errors import LLMOutputError, LLMQuotaError
from .llm import invoke_structured
from .prompts import RELEVANCE_SYSTEM
from .schemas import TitleVerdicts

PROMPT_VERSION = "v1"  # bump to invalidate the on-disk verdict cache when the prompt changes
BATCH_SIZE = 60  # unique borderline titles per LLM call
SNIPPET_CHARS = 160

# Words that do not tell us what the job IS. They are ignored when comparing titles.
_LEVEL = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "entry", "level",
    "head", "chief", "trainee", "intern", "i", "ii", "iii", "iv", "v",
}
_STOP = {"and", "or", "of", "the", "for", "in", "at", "to", "with", "a", "an", "on", "as"}
_NOISE = {"remote", "hybrid", "urgent", "hiring", "opening", "immediate", "vacancy", "wanted"}
_IGNORED = _LEVEL | _STOP | _NOISE
_FILLER = _STOP | _NOISE  # dropped from postings. Level words are NOT: "Data Entry Analyst" != "Data Analyst"


def _stem(token: str) -> str:
    """Crude plural handling so 'analysts' matches 'analyst'. Applied to both sides."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokens(text: str | None) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower())]


def core_tokens(text: str | None) -> list[str]:
    """The informative words of a REQUESTED title variant: level, filler and noise words removed,
    so 'Senior Data Analyst' and 'Data Analyst' ask for the same thing."""
    return [t for t in tokens(text) if t not in _IGNORED]


def body_tokens(text: str | None) -> list[str]:
    """Words of a posting's title or description. Only filler is removed, so a word that really
    sits between two others (the 'entry' in 'Data Entry Analyst') still breaks the phrase."""
    return [t for t in tokens(text) if t not in _FILLER]


def _contains_phrase(haystack: list[str], phrase: list[str]) -> bool:
    n = len(phrase)
    return n > 0 and any(haystack[i : i + n] == phrase for i in range(len(haystack) - n + 1))


@dataclass(frozen=True)
class Judgement:
    verdict: str  # "include" | "exclude" | "borderline"
    reason: str


def judge_posting(posting: dict[str, Any], variants: list[str]) -> Judgement:
    """Rule-based judgement from title and description evidence. Pure and deterministic."""
    title_core = body_tokens(posting.get("title"))
    description = posting.get("description") or ""
    desc_core = body_tokens(description)
    cores = [(v, core_tokens(v) or tokens(v)) for v in variants]
    cores = [(v, c) for v, c in cores if c]

    for variant, core in cores:
        if _contains_phrase(title_core, core):
            return Judgement("include", f"title contains '{variant}'")
    for variant, core in cores:
        if set(core) <= set(title_core):
            return Judgement(
                "borderline", f"title has all words of '{variant}' ({', '.join(core)}) but not as a phrase"
            )

    for variant, core in cores:
        shared = sorted(set(core) & set(title_core))
        if shared:
            return Judgement("borderline", f"title shares '{', '.join(shared)}' with '{variant}' but not the full role")
    for variant, core in cores:
        if _contains_phrase(desc_core, core):
            return Judgement("borderline", f"title does not match, but the description mentions '{variant}'")

    wanted = ", ".join(f"'{v}'" for v, _ in cores)
    if not description.strip():
        return Judgement("exclude", f"title shares no words with {wanted}; no description available to check")
    return Judgement("exclude", f"no title or description evidence of {wanted}")


@dataclass
class RelevanceResult:
    relevant: list[dict[str, Any]] = field(default_factory=list)
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _title_key(posting: dict[str, Any]) -> str:
    """Verdicts are per unique title. A posting with no title is keyed by its own id."""
    key = " ".join(re.findall(r"[a-z0-9]+", (posting.get("title") or "").lower()))
    return key or f"id:{posting.get('id', '')}"


def _snippet(posting: dict[str, Any]) -> str:
    text = re.sub(r"\s+", " ", posting.get("description") or "").replace("|", "/").strip()
    return text[:SNIPPET_CHARS] or "(no description)"


class RelevanceFilter:
    def __init__(self, llm: Any, cache_dir: Path | str | None = None, batch_size: int = BATCH_SIZE):
        self.llm = llm
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.batch_size = batch_size

    # ------------------------------------------------------------------ main entry
    def run(
        self,
        postings: list[dict[str, Any]],
        variants: list[str],
        role: str,
        known_verdicts: dict[str, dict[str, Any]] | None = None,
    ) -> RelevanceResult:
        result = RelevanceResult(verdicts=dict(known_verdicts or {}))
        if not postings:
            return result

        # The requested role itself always counts as an accepted title.
        accepted: list[str] = []
        for v in [*variants, role]:
            if v and v.strip() and v.strip().lower() not in [a.lower() for a in accepted]:
                accepted.append(v.strip())

        judged = [(p, judge_posting(p, accepted)) for p in postings]

        # Unique borderline titles that still need a verdict.
        pending: dict[str, dict[str, str]] = {}
        for p, j in judged:
            key = _title_key(p)
            if j.verdict == "borderline" and key not in result.verdicts and key not in pending:
                pending[key] = {"title": p.get("title") or "(no title)", "snippet": _snippet(p)}

        cache_hits = 0
        cache = self._load_cache(role, accepted) if pending else {}
        for key in list(pending):
            if key in cache:
                result.verdicts[key] = {**cache[key], "source": "cache"}
                del pending[key]
                cache_hits += 1

        llm_calls, error = self._classify(pending, role, accepted, result.verdicts, cache)

        # Apply rules + verdicts. Postings themselves are never modified.
        stats = {"fetched": len(postings), "relevant": 0, "excluded_rule": 0, "excluded_llm": 0,
                 "kept_unverified": 0, "borderline_titles": len(pending) + cache_hits,
                 "llm_calls": llm_calls, "cache_hits": cache_hits}
        for p, j in judged:
            if j.verdict == "include":
                result.relevant.append(p)
            elif j.verdict == "exclude":
                result.exclusions.append(self._record(p, j.reason, "rule"))
            else:
                v = result.verdicts[_title_key(p)]
                if v["relevant"]:
                    result.relevant.append(p)
                    if v.get("source") == "fallback":
                        stats["kept_unverified"] += 1
                else:
                    result.exclusions.append(self._record(p, f"model review: {v['reason']}", "llm"))
        stats["relevant"] = len(result.relevant)
        stats["excluded_rule"] = sum(1 for e in result.exclusions if e["source"] == "rule")
        stats["excluded_llm"] = sum(1 for e in result.exclusions if e["source"] == "llm")
        result.stats = stats
        result.notes = self._notes(stats, result.exclusions, error)
        return result

    # ------------------------------------------------------------------ LLM layer
    def _classify(self, pending, role, accepted, verdicts, cache) -> tuple[int, str]:
        """Classify pending titles in batches. Failures keep the posting (never silently drop)."""
        items = list(pending.items())
        calls = 0
        error = ""
        new_cache: dict[str, dict[str, Any]] = {}
        for start in range(0, len(items), self.batch_size):
            chunk = items[start : start + self.batch_size]
            answered: dict[int, Any] = {}
            if not error:  # after one failure do not hammer a quota-limited API for later batches
                calls += 1
                try:
                    answered = self._ask(chunk, role, accepted)
                except (LLMQuotaError, LLMOutputError) as exc:
                    error = str(exc)
            for i, (key, _item) in enumerate(chunk, 1):
                if i in answered:
                    verdict = {"relevant": bool(answered[i].relevant), "reason": answered[i].reason.strip() or "no reason given", "source": "llm"}
                    new_cache[key] = {"relevant": verdict["relevant"], "reason": verdict["reason"]}
                else:
                    why = "model review unavailable" if error else "model gave no verdict"
                    verdict = {"relevant": True, "reason": f"kept unverified: {why}", "source": "fallback"}
                verdicts[key] = verdict
        if new_cache:  # only real model verdicts are cached; fallbacks must be retried next time
            self._save_cache(role, accepted, {**cache, **new_cache})
        return calls, error

    def _ask(self, chunk, role, accepted):
        lines = [f"{i}. Title: {item['title']} | Snippet: {item['snippet']}" for i, (_k, item) in enumerate(chunk, 1)]
        human = (
            f"Requested role: {role}\nAccepted title variants: {', '.join(accepted)}\n\n"
            "Candidate postings:\n" + "\n".join(lines)
        )
        out: TitleVerdicts = invoke_structured(
            self.llm.with_structured_output(TitleVerdicts),
            [SystemMessage(content=RELEVANCE_SYSTEM), HumanMessage(content=human)],
        )
        answered: dict[int, Any] = {}
        for v in out.verdicts:
            if 1 <= v.index <= len(chunk) and v.index not in answered:  # ignore invented / duplicate numbers
                answered[v.index] = v
        return answered

    # ------------------------------------------------------------------ disk cache
    def _cache_path(self, role: str, accepted: list[str]) -> Path | None:
        if not self.cache_dir:
            return None
        raw = "|".join([PROMPT_VERSION, " ".join(tokens(role)), *sorted(" ".join(tokens(v)) for v in accepted)])
        return self.cache_dir / "relevance" / f"{hashlib.sha256(raw.encode()).hexdigest()[:24]}.json"

    def _load_cache(self, role, accepted) -> dict[str, dict[str, Any]]:
        path = self._cache_path(role, accepted)
        try:
            if path and path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError):
            pass
        return {}

    def _save_cache(self, role, accepted, data) -> None:
        path = self._cache_path(role, accepted)
        try:
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass  # cache is best-effort

    # ------------------------------------------------------------------ reporting helpers
    @staticmethod
    def _record(posting: dict[str, Any], reason: str, source: str) -> dict[str, Any]:
        return {"id": posting.get("id", ""), "title": posting.get("title", ""),
                "company": posting.get("company", ""), "reason": reason, "source": source}

    @staticmethod
    def _notes(stats, exclusions, error) -> list[str]:
        notes = [
            f"Relevance check: kept {stats['relevant']} of {stats['fetched']} postings "
            f"({stats['excluded_rule']} excluded on title/description evidence, "
            f"{stats['excluded_llm']} excluded after model review of {stats['borderline_titles']} borderline title(s); "
            f"{stats['llm_calls']} model call(s), {stats['cache_hits']} title(s) answered from cache)."
        ]
        if stats["kept_unverified"]:
            detail = f" ({error})" if error else ""
            notes.append(
                f"{stats['kept_unverified']} borderline posting(s) were kept unverified because the model "
                f"review was incomplete{detail}."
            )
        examples: list[str] = []
        for e in exclusions:
            if e["title"] and e["title"] not in examples:
                examples.append(e["title"])
            if len(examples) == 5:
                break
        if examples:
            notes.append("Examples of excluded titles: " + "; ".join(f"'{t}'" for t in examples) + ".")
        return notes
