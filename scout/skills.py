"""Deterministic skill demand analysis: no LLM, no network, no randomness, no mutation of the postings.

How a skill is counted:
  * Only the postings passed in are analysed (the relevant postings of the current run).
  * A posting is "analysable" when its normalised description has at least MIN_DESCRIPTION_CHARS characters.
  * The text searched is "title | description". A skill counts at most ONCE per posting.
  * Matching is catalogue-based (scout/skill_catalogue.py): whole-token, longest alias first, so "SQL Server"
    is not also counted as SQL. Case is ignored except for the documented ambiguous acronyms.
  * Nothing is inferred: "Django" does not add "Python".
Every count and percentage is a LOWER BOUND: Adzuna's search API returns description snippets, and a skill
mentioned only in the part of the text we never see is not counted.
"""
import html
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any

from .analysis_schemas import DescriptionEvidence, SkillAnalysis, SkillStat
from .skill_catalogue import CATALOGUE, CATALOGUE_VERSION, Alias, SkillDef

MIN_DESCRIPTION_CHARS = 50
SKILL_BATCH_SIZE = 50
TOP_TECHNICAL = 15
TOP_SOFT = 5
MIN_SUPPORT = 2
TRUNCATION_SHARE = 0.8
TRUNCATION_MIN_SAMPLE = 5

BASIS = (
    "Lower-bound estimates. A skill is counted only when its name appears in the posting title or in the "
    "description text Adzuna returned, which is usually a short snippet rather than the full description. "
    "A skill mentioned only in the unseen part of a posting is not counted, so true demand is at least these "
    f"figures. Percentages use postings with at least {MIN_DESCRIPTION_CHARS} characters of description as the "
    "denominator. Skills come from a fixed catalogue, so skills outside it are not reported."
)

_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_DASHES = {c: "-" for c in map(ord, "‐‑‒–—―−")}


def normalise_text(value: Any) -> str:
    """Unescape HTML entities, drop tags, NFKC-normalise, unify dashes, remove zero-width characters, collapse spaces."""
    if not isinstance(value, str):
        return ""
    text = html.unescape(value)
    text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH).translate(_DASHES)
    return " ".join(text.split())


# ----------------------------------------------------------------------------- matching
def _pattern(alias: Alias) -> re.Pattern[str]:
    body = r"\s+".join(re.escape(part) for part in alias.text.split(" "))
    ends_with_symbol = not (alias.text[-1].isalnum() or alias.text[-1] == "_")
    right = r"(?![A-Za-z_])" if ends_with_symbol else r"(?![A-Za-z0-9_])"  # "C++17" still matches "C++"
    guard = ""
    if alias.not_before:
        guard = r"(?!\s+(?:" + "|".join(re.escape(w) for w in alias.not_before) + r")(?![A-Za-z0-9_]))"
    flags = 0 if alias.case_sensitive else re.IGNORECASE
    return re.compile(r"(?<![A-Za-z0-9_])" + body + right + guard, flags)


# Optional adverb between a verb cue and the word: "will also excel", "can really excel".
_ADVERB = r"(?:(?:[A-Za-z]+ly|also|further|still|just)\s+)?"


def _before_guard(alias: Alias) -> re.Pattern[str] | None:
    """Matches the END of the text before an alias when the previous word marks an ordinary-English use."""
    if not alias.not_after:
        return None
    words = "|".join(re.escape(w) for w in alias.not_after)
    return re.compile(r"(?<![A-Za-z0-9_])(?:" + words + r")\s+" + _ADVERB + r"$", re.IGNORECASE)


@lru_cache(maxsize=8)
def _compiled(catalogue: tuple[SkillDef, ...]) -> tuple[tuple[str, re.Pattern[str], re.Pattern[str] | None], ...]:
    rows = [(a.text, skill.id, _pattern(a), _before_guard(a)) for skill in catalogue for a in skill.aliases]
    rows.sort(key=lambda r: (-len(r[0]), r[0]))  # longest alias first, then a fixed order
    return tuple((skill_id, pattern, guard) for _, skill_id, pattern, guard in rows)


def find_skills(text: str, catalogue: tuple[SkillDef, ...] = CATALOGUE) -> dict[str, set[str]]:
    """{skill_id: {spellings found}} for already-normalised text. A skill appears once however often it occurs."""
    taken: list[tuple[int, int]] = []
    found: dict[str, set[str]] = {}
    for skill_id, pattern, before_guard in _compiled(catalogue):
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < e and s < end for s, e in taken):  # inside a longer alias already matched
                continue
            if before_guard and before_guard.search(text[:start]):  # e.g. "ability to excel": the verb, not the tool
                continue
            taken.append((start, end))
            found.setdefault(skill_id, set()).add(match.group(0))
    return found


# ----------------------------------------------------------------------------- batching
class _Partial:
    """Per-batch tallies. Merging partials in batch order gives exactly the single-pass result."""

    def __init__(self) -> None:
        self.analysable = 0
        self.no_text = 0
        self.with_any = 0
        self.ids: dict[str, list[str]] = {}
        self.forms: dict[str, Counter[str]] = {}

    def merge(self, other: "_Partial") -> None:
        self.analysable += other.analysable
        self.no_text += other.no_text
        self.with_any += other.with_any
        for skill_id, ids in other.ids.items():
            self.ids.setdefault(skill_id, []).extend(ids)
        for skill_id, forms in other.forms.items():
            self.forms.setdefault(skill_id, Counter()).update(forms)


def _analyse_batch(batch: list[dict[str, Any]], catalogue: tuple[SkillDef, ...]) -> _Partial:
    part = _Partial()
    for posting in batch:
        description = normalise_text(posting.get("description"))
        if len(description) < MIN_DESCRIPTION_CHARS:
            part.no_text += 1
            continue
        part.analysable += 1
        text = f"{normalise_text(posting.get('title'))} | {description}"
        found = find_skills(text, catalogue)
        if found:
            part.with_any += 1
        pid = str(posting.get("id", ""))
        for skill_id, forms in found.items():
            part.ids.setdefault(skill_id, []).append(pid)
            part.forms.setdefault(skill_id, Counter()).update(forms)
    return part


def _evidence(postings: list[dict[str, Any]]) -> DescriptionEvidence:
    lengths = [len(p["description"]) for p in postings if isinstance(p.get("description"), str) and p["description"].strip()]
    if not lengths:
        return DescriptionEvidence(described_postings=0)
    common_length, common_count = Counter(lengths).most_common(1)[0]
    suspected = len(lengths) >= TRUNCATION_MIN_SAMPLE and common_count / len(lengths) >= TRUNCATION_SHARE
    note = ""
    if suspected:
        note = (
            f"{common_count} of {len(lengths)} descriptions are exactly {common_length} characters long, "
            "which indicates truncation: the text is a snippet, not the full description."
        )
    return DescriptionEvidence(
        described_postings=len(lengths), min_length=min(lengths), max_length=max(lengths),
        most_common_length=common_length, most_common_count=common_count,
        truncation_suspected=suspected, note=note,
    )


# ----------------------------------------------------------------------------- main entry
def analyse_skills(postings: list[dict[str, Any]], catalogue: tuple[SkillDef, ...] = CATALOGUE,
                   batch_size: int = SKILL_BATCH_SIZE) -> SkillAnalysis:
    """Skill demand across `postings` (the relevant postings of one run). Never mutates them."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    total = _Partial()
    for i in range(0, len(postings), batch_size):
        total.merge(_analyse_batch(postings[i:i + batch_size], catalogue))

    by_id = {s.id: s for s in catalogue}
    analysable = total.analysable

    def stat(skill_id: str) -> SkillStat:
        ids = total.ids[skill_id]
        return SkillStat(
            id=skill_id, name=by_id[skill_id].name, kind=by_id[skill_id].kind,  # type: ignore[arg-type]
            count=len(ids), pct=round(len(ids) * 100 / analysable, 1), supporting_ids=list(ids),
            matched_forms=dict(sorted(total.forms[skill_id].items())),
        )

    stats = [stat(sid) for sid in total.ids] if analysable else []
    ranked = {
        kind: sorted((s for s in stats if s.kind == kind), key=lambda s: (-s.count, s.name.lower()))
        for kind in ("technical", "soft")
    }
    technical = [s for s in ranked["technical"] if s.count >= MIN_SUPPORT][:TOP_TECHNICAL]
    soft = [s for s in ranked["soft"] if s.count >= MIN_SUPPORT][:TOP_SOFT]

    relevant = len(postings)
    if relevant == 0:
        status, reason = "no_postings", "There are no relevant postings to analyse."
    elif analysable == 0:
        status = "no_text"
        reason = f"No relevant posting has at least {MIN_DESCRIPTION_CHARS} characters of description text."
    elif not technical and not soft:
        status = "no_matches"
        reason = (f"No catalogue skill is mentioned in at least {MIN_SUPPORT} of the {analysable} analysable postings.")
    else:
        status = "available"
        reason = f"{analysable} of {relevant} relevant postings have enough description text to analyse."

    notes: list[str] = []
    evidence = _evidence(postings)
    if evidence.note:
        notes.append(evidence.note)
    if total.no_text and analysable:
        notes.append(f"{total.no_text} posting(s) had under {MIN_DESCRIPTION_CHARS} characters of description and were not analysed.")

    return SkillAnalysis(
        status=status, reason=reason, basis=BASIS, relevant_postings=relevant, analysable_postings=analysable,
        no_text_postings=total.no_text, min_description_chars=MIN_DESCRIPTION_CHARS, min_support=MIN_SUPPORT,
        batch_size=batch_size, technical=technical, soft=soft,
        technical_found=len(ranked["technical"]), soft_found=len(ranked["soft"]),
        postings_with_any_skill=total.with_any,
        catalogue_coverage_pct=round(total.with_any * 100 / analysable, 1) if analysable else None,
        evidence=evidence, catalogue_version=CATALOGUE_VERSION, catalogue_size=len(catalogue), notes=notes,
    )


# ----------------------------------------------------------------------------- presentation helpers
def _model(analysis: SkillAnalysis | dict[str, Any]) -> SkillAnalysis:
    return analysis if isinstance(analysis, SkillAnalysis) else SkillAnalysis.model_validate(analysis)


def summary_line(analysis: SkillAnalysis | dict[str, Any]) -> str:
    a = _model(analysis)
    return (
        f"Skill analysis (lower bounds, catalogue {a.catalogue_version}): status={a.status}; "
        f"{a.analysable_postings} of {a.relevant_postings} relevant postings analysable; "
        f"{len(a.technical)} technical and {len(a.soft)} soft skills listed."
    )


def _skill_line(s: SkillStat, a: SkillAnalysis, confidence: dict[str, Any] | None) -> str:
    line = f"- {s.name}: at least {s.count} of {a.analysable_postings} postings (at least {s.pct}%)"
    tag = (confidence or {}).get(f"skill:{s.id}")
    if tag:
        line += f" - Confidence: {tag['level']} (n={tag['n']})"
    return line


def markdown_section(analysis: SkillAnalysis | dict[str, Any], confidence: dict[str, Any] | None = None) -> list[str]:
    """Report lines. `confidence` is the optional {tag key: tag dict} mapping from scout.confidence."""
    a = _model(analysis)
    lines = ["## Skills in demand (lower-bound estimates from description snippets)", f"- Status: **{a.status}**. {a.reason}"]
    tag = (confidence or {}).get("skills")
    if tag:
        lines.append(f"- Confidence: **{tag['level']}** (n={tag['n']}); the limits behind it are listed under Confidence.")
    lines.append(f"- {a.basis}")
    for note in a.notes:
        lines.append(f"- {note}")
    if a.status in ("available", "no_matches"):
        if a.catalogue_coverage_pct is not None:
            lines.append(
                f"- Catalogue coverage: {a.postings_with_any_skill} of {a.analysable_postings} analysable postings "
                f"({a.catalogue_coverage_pct}%) mention at least one of the {a.catalogue_size} catalogued skills."
            )
        if a.technical:
            lines.append(f"- Technical skills (top {len(a.technical)}; each needs at least {a.min_support} postings):")
            lines += ["  " + _skill_line(s, a, confidence) for s in a.technical]
        if a.soft:
            lines.append(f"- Soft skills (top {len(a.soft)}; phrases only):")
            lines += ["  " + _skill_line(s, a, confidence) for s in a.soft]
        hidden = (a.technical_found - len(a.technical)) + (a.soft_found - len(a.soft))
        if hidden:
            lines.append(f"- {hidden} further catalogue skill(s) matched but are not listed (too few postings or outside the top lists).")
    return lines
