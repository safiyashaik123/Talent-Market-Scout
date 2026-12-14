"""Graph nodes. Each node is a small function: read state, do ONE job, return the changed keys."""
import json
import math
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .adzuna_client import ADZUNA_COUNTRIES
from .brief import build_brief, render_markdown
from .confidence import assign_confidence
from .confidence import markdown_section as confidence_markdown
from .confidence import summary_line as confidence_summary
from .config import Settings
from .dedupe import dedupe_postings
from .demand import analyse_demand as compute_demand_analysis
from .demand import markdown_section as demand_markdown
from .demand import summary_line as demand_summary
from .llm import invoke_structured
from .prompts import CLARITY_SYSTEM, FETCH_SYSTEM, PLAN_SYSTEM
from .relevance import RelevanceFilter
from .salary import analyse_salary as compute_salary_analysis
from .salary import markdown_section as salary_markdown
from .salary import summary_line as salary_summary
from .schemas import ClarityCheck, SearchPlan
from .skills import analyse_skills as compute_skill_analysis
from .skills import markdown_section as skills_markdown
from .skills import summary_line as skills_summary

MAX_TOOL_CALLS = 3
MIN_SALARY_RECORDS = 5  # eligible salary ranges required before any statistic is shown


def _answer_text(reply: Any) -> str:
    """The UI may resume with a string, a list of answers, or a dict. Normalise to text."""
    if isinstance(reply, str):
        return reply.strip()
    if isinstance(reply, (list, tuple)):
        return "; ".join(str(x).strip() for x in reply if str(x).strip())
    if isinstance(reply, dict):
        return json.dumps(reply)
    return str(reply or "").strip()


def _clarification_text(state: dict) -> str:
    history = state.get("clarification_answers") or []
    if not history:
        return ""
    lines = ["Clarification so far:"]
    for h in history:
        lines.append(f"Questions: {' | '.join(h['questions'])}")
        lines.append(f"User answer: {h['answer'] or '(blank)'}")
    return "\n".join(lines)


class ScoutNodes:
    def __init__(self, llm: Any, search_tool: Any, settings: Settings,
                 clock: Callable[[], datetime] | None = None):
        self.llm = llm
        self.search_tool = search_tool
        self.settings = settings
        # Injected so tests (and reruns) get reproducible recency figures; the default is the real clock.
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    # ---------------------------------------------------------------- Step 1
    def intake(self, state: dict) -> dict:
        role = (state.get("role") or "").strip()
        location = (state.get("location") or "").strip()
        details = (state.get("details") or "").strip()
        return {
            "role": role,
            "location": location,
            "details": details,
            "is_clear": False,
            "clarification_answers": [],
            "clarification_rounds": 0,
            "postings": [],
            "retry_count": 0,
            "total_available": 0,
            "run_notes": [f"Request: role='{role}', location='{location}', details='{details}'."],
        }

    # ---------------------------------------------------------------- Step 2
    def check_clarity(self, state: dict) -> dict:
        role, location = state["role"], state["location"]
        rounds = state.get("clarification_rounds", 0)

        # Cheap deterministic guard: no point asking the LLM about an empty field.
        if not role or not location:
            missing = [n for n, v in (("job role", role), ("location", location)) if not v]
            if rounds >= self.settings.max_clarify_rounds:
                return {
                    "is_clear": False,
                    "fatal_error": f"The request is missing its {' and '.join(missing)} after {rounds} clarification round(s).",
                }
            return {
                "is_clear": False,
                "clarifying_questions": [f"What {m} should I research?" for m in missing],
                "resolved_role": role,
                "resolved_location": location,
            }

        text = f"Role: {role}\nLocation: {location}\nDetails: {state.get('details') or '(none)'}"
        extra = _clarification_text(state)
        if extra:
            text += "\n\n" + extra
        check: ClarityCheck = invoke_structured(
            self.llm.with_structured_output(ClarityCheck),
            [SystemMessage(content=CLARITY_SYSTEM), HumanMessage(content=text)],
        )
        questions = [q.strip() for q in check.questions if q.strip()][:3]
        is_clear = check.is_clear or not questions  # "unclear" but no question to ask = go on
        notes = [f"Assumption: {a}" for a in check.assumptions]
        if not is_clear and rounds >= self.settings.max_clarify_rounds:
            notes.append(
                f"Clarification limit reached ({rounds} round(s)); continuing with the best interpretation: "
                f"'{check.role}' in '{check.location}'."
            )
        return {
            "is_clear": is_clear,
            "clarifying_questions": questions,
            "resolved_role": check.role.strip() or role,
            "resolved_location": check.location.strip() or location,
            "run_notes": notes,
        }

    def clarify(self, state: dict) -> dict:
        """The human-in-the-loop pause.

        Rules from the LangGraph docs: on resume this node re-runs from the TOP, so there must be
        no side effects before interrupt(); and interrupt() must not sit inside a bare try/except.
        """
        questions = state.get("clarifying_questions", [])
        rounds = state.get("clarification_rounds", 0)
        reply = interrupt({"type": "clarification", "round": rounds + 1, "questions": questions})
        answer = _answer_text(reply)
        history = list(state.get("clarification_answers", []))
        history.append({"round": rounds + 1, "questions": questions, "answer": answer})
        return {
            "clarification_answers": history,
            "clarification_rounds": rounds + 1,
            "run_notes": [f"Asked: {' | '.join(questions)} -> Answered: {answer or '(blank)'}"],
        }

    # ---------------------------------------------------------------- Step 3
    def plan(self, state: dict) -> dict:
        role = state.get("resolved_role") or state["role"]
        location = state.get("resolved_location") or state["location"]
        text = f"Role: {role}\nLocation: {location}\nDetails: {state.get('details') or '(none)'}"
        extra = _clarification_text(state)
        if extra:
            text += "\n\n" + extra
        plan: SearchPlan = invoke_structured(
            self.llm.with_structured_output(SearchPlan),
            [SystemMessage(content=PLAN_SYSTEM), HumanMessage(content=text)],
        )
        country = plan.country_code.lower().strip()
        if country not in ADZUNA_COUNTRIES:
            return {
                "fatal_error": (
                    f"Adzuna has no job data for '{location}' (country code '{country}'). "
                    "I can't produce an evidence-backed brief for this location."
                )
            }
        variants: list[str] = []
        for v in plan.title_variants:
            v = v.strip()
            if v and v.lower() not in [x.lower() for x in variants]:
                variants.append(v)
        variants = (variants or [role])[:MAX_TOOL_CALLS]
        clean = {
            "country_code": country,
            "title_variants": variants,
            "where": plan.where.strip(),
            "max_days_old": min(max(plan.max_days_old, 1), 365),
            "target_postings": min(max(plan.target_postings, 20), 300),
            "rationale": plan.rationale,
        }
        return {
            "search_plan": clean,
            "run_notes": [
                f"Search plan: country={country}, where='{clean['where'] or 'whole country'}', "
                f"titles={variants}, last {clean['max_days_old']} days, target {clean['target_postings']} postings."
            ],
        }

    def fetch(self, state: dict) -> dict:
        """Let the model call the jobs tool, then run the calls with guard-rails.

        The model chooses WHICH title keywords to search (`what`). Country, location, recency and
        paging come from the validated plan, so a wrong model guess cannot send us to the wrong market.
        """
        plan = state["search_plan"]
        messages = [
            SystemMessage(content=FETCH_SYSTEM),
            HumanMessage(content="Search plan:\n" + json.dumps(plan, indent=2)),
        ]
        ai = self.llm.bind_tools([self.search_tool]).invoke(messages)
        calls = list(getattr(ai, "tool_calls", None) or [])[:MAX_TOOL_CALLS]
        notes: list[str] = []
        if not calls:
            calls = [{"name": self.search_tool.name, "args": {"what": v}} for v in plan["title_variants"]]
            notes.append("The model made no tool call, so the search plan's title variants were searched directly.")

        per_call_target = math.ceil(plan["target_postings"] / max(1, len(calls)))
        pages = max(1, min(3, math.ceil(per_call_target / 50)))

        new_postings: list[dict[str, Any]] = []
        errors: list[str] = []
        fatal = ""
        total_available = state.get("total_available", 0)
        for call in calls:
            what = str((call.get("args") or {}).get("what") or plan["title_variants"][0]).strip()
            out = self.search_tool.invoke(
                {
                    "country": plan["country_code"],
                    "what": what,
                    "where": plan["where"],
                    "max_days_old": plan["max_days_old"],
                    "results_per_page": 50,
                    "pages": pages,
                }
            )
            new_postings.extend(out.get("postings", []))
            total_available = max(total_available, out.get("total_count", 0))
            if out.get("error"):
                errors.append(f"search '{what}': {out['error']}")
                if out.get("error_type") == "auth":
                    fatal = out["error"]

        before = len(state.get("postings", []))
        merged = dedupe_postings(list(state.get("postings", [])) + new_postings)
        round_no = state.get("retry_count", 0) + 1
        notes.append(
            f"Fetch round {round_no}: {len(new_postings)} postings returned, "
            f"{len(merged) - before} new after removing duplicates ({len(merged)} total)."
        )
        update: dict[str, Any] = {
            "postings": merged,
            "total_available": total_available,
            "fetch_errors": errors,
            "run_notes": notes,
        }
        if fatal:
            update["fatal_error"] = fatal
        return update

    def filter_relevance(self, state: dict) -> dict:
        """Decide which fetched postings fit the requested role. Nothing is deleted or edited:
        `postings` keeps everything; `relevant_postings` and `exclusions` record the decision."""
        if state.get("fatal_error") or not state.get("postings"):
            return {"relevant_postings": [], "exclusions": []}
        plan = state["search_plan"]
        role = state.get("resolved_role") or state["role"]
        result = RelevanceFilter(self.llm, cache_dir=self.settings.cache_dir).run(
            state["postings"], plan["title_variants"], role, state.get("relevance_verdicts", {})
        )
        return {
            "relevant_postings": result.relevant,
            "exclusions": result.exclusions,
            "relevance_verdicts": result.verdicts,
            "relevance_stats": result.stats,  # kept for the confidence tags (share of unverified postings)
            "run_notes": result.notes,
        }

    def analyse_salary(self, state: dict) -> dict:
        """Deterministic salary statistics over the RELEVANT postings. No LLM, no network.

        The country analysed is the one the search plan requested from Adzuna; each posting's own
        `source_country` (stamped from the request that returned it) must match, so currencies are never
        pooled. Postings are read, never modified."""
        country = (state.get("search_plan") or {}).get("country_code", "")
        analysis = compute_salary_analysis(state.get("relevant_postings", []), country, min_records=MIN_SALARY_RECORDS)
        return {"salary_analysis": analysis.model_dump(), "run_notes": [salary_summary(analysis)]}

    def _salary_lines(self, state: dict) -> list[str]:
        if state.get("salary_analysis"):
            return salary_markdown(state["salary_analysis"])
        return ["## Salary analysis", "- Not run."]

    def analyse_skills(self, state: dict) -> dict:
        """Deterministic skill demand over the RELEVANT postings of this run only. No LLM, no network."""
        analysis = compute_skill_analysis(state.get("relevant_postings", []))
        return {"skill_analysis": analysis.model_dump(), "run_notes": [skills_summary(analysis)]}

    def analyse_demand(self, state: dict) -> dict:
        """Deterministic employer / recency / contract picture of the RELEVANT postings. No LLM, no network."""
        analysis = compute_demand_analysis(
            state.get("relevant_postings", []),
            self.clock(),
            fetched_postings=len(state.get("postings", [])),
            total_available=state.get("total_available") or None,
            max_days_old=(state.get("search_plan") or {}).get("max_days_old"),
        )
        return {"demand_analysis": analysis.model_dump(), "run_notes": [demand_summary(analysis)]}

    def assign_confidence(self, state: dict) -> dict:
        """Deterministic Low/Medium/High tags from sample size and evidence quality. No LLM."""
        tags = assign_confidence(
            relevant=len(state.get("relevant_postings", [])),
            min_postings=self.settings.min_postings,
            relevance_stats=state.get("relevance_stats"),
            demand=state.get("demand_analysis"),
            salary=state.get("salary_analysis"),
            skills=state.get("skill_analysis"),
        )
        return {"confidence_tags": tags, "run_notes": [confidence_summary(tags)]}

    def broaden(self, state: dict) -> dict:
        """Widen the search (deterministic, so the behaviour is predictable and explainable)."""
        retry = state.get("retry_count", 0) + 1
        plan = dict(state["search_plan"])
        if retry == 1:
            plan["max_days_old"] = max(plan["max_days_old"], 90)
            msg = f"Broadened search (retry 1): postings from the last {plan['max_days_old']} days."
        else:
            plan["max_days_old"] = max(plan["max_days_old"], 180)
            had_where = plan["where"]
            plan["where"] = ""
            msg = (
                f"Broadened search (retry {retry}): last {plan['max_days_old']} days"
                + (f" and whole country instead of '{had_where}'." if had_where else ".")
            )
        return {"search_plan": plan, "retry_count": retry, "run_notes": [msg]}

    # ---------------------------------------------------------------- outputs
    def preview(self, state: dict) -> dict:
        """DAY 1 PLACEHOLDER for the analysis + brief. Real counts only, no LLM, nothing invented."""
        fetched = state.get("postings", [])
        postings = state.get("relevant_postings", [])  # only postings judged relevant to the role
        plan = state.get("search_plan", {})
        notes = []
        if len(postings) < self.settings.min_postings:
            notes.append(
                f"Only {len(postings)} relevant postings found (target minimum {self.settings.min_postings}); "
                "treat all findings as directional."
            )
        tags = state.get("confidence_tags") or {}
        lines = [
            f"# Market snapshot (Day 4 analysis): {state.get('resolved_role') or state['role']}, "
            f"{state.get('resolved_location') or state['location']}",
            "",
            f"- Unique postings fetched: {len(fetched)}; relevant to the requested role: **{len(postings)}** "
            f"({len(state.get('exclusions', []))} excluded, reasons in run notes; "
            f"Adzuna reports about {state.get('total_available', 0)} matches)",
            "",
            *(demand_markdown(state["demand_analysis"], tags) if state.get("demand_analysis")
              else ["## Market demand", "- Not run."]),
            "",
            *self._salary_lines(state),  # unchanged: the salary section carries no extra lines
            "",
            *(skills_markdown(state["skill_analysis"], tags) if state.get("skill_analysis")
              else ["## Skills in demand", "- Not run."]),
            "",
            *(confidence_markdown(tags) if tags else ["## Confidence", "- Not run."]),
        ]
        lines += ["", "## Sample titles"]
        lines += [f"- {p['title']} ({p['company'] or 'unknown'})" for p in postings[:5]] or ["- none"]
        lines += ["", "## Run notes"] + [f"- {n}" for n in state.get("run_notes", []) + notes]
        return {"report_markdown": "\n".join(lines), "run_notes": notes}

    def write_brief(self, state: dict) -> dict:
        """Day 5: turn the final state into the structured brief (Pydantic) and its Markdown. Deterministic, no LLM.

        Runs after `preview` (successful runs) and after `failed` (so a failed run also gets an honest brief).
        A bug here must never destroy the analysis, so any error is recorded and the report is left as it is."""
        try:
            brief = build_brief(state, self.clock(), aggregate_only=bool(state.get("aggregate_only")))
            return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief)}
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            message = f"{type(exc).__name__}: {exc}"
            return {"brief_error": message, "run_notes": [f"The brief could not be built ({message})."]}

    def failed(self, state: dict) -> dict:
        """Explain the failure. We never fall back to made-up market insights."""
        reason = state.get("fatal_error")
        if not reason and state.get("postings") and not state.get("relevant_postings"):
            reason = (
                f"{len(state['postings'])} postings were fetched but none were relevant to "
                f"'{state.get('resolved_role') or state.get('role')}', even after broadening the search."
            )
        if not reason:
            reason = "No job postings could be retrieved for this request, even after broadening the search."
        lines = ["# Could not produce a market brief", "", f"**Reason:** {reason}", ""]
        if state.get("fetch_errors"):
            lines += ["## Jobs API errors"] + [f"- {e}" for e in state["fetch_errors"]] + [""]
        lines += ["## Run notes"] + [f"- {n}" for n in state.get("run_notes", [])]
        return {"report_markdown": "\n".join(lines), "fatal_error": reason}
