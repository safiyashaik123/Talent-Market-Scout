"""Routing functions used by conditional edges. They only READ state and return a label."""
from .config import Settings


class Routers:
    def __init__(self, settings: Settings):
        self.settings = settings

    def after_clarity(self, state: dict) -> str:
        """Decision 1: request clear? -> plan | ask the user | stop."""
        if state.get("fatal_error"):
            return "failed"
        if state.get("is_clear"):
            return "plan"
        if state.get("clarification_rounds", 0) >= self.settings.max_clarify_rounds:
            return "plan"  # vague answers: proceed with assumptions (noted in run notes)
        return "clarify"

    def after_plan(self, state: dict) -> str:
        return "failed" if state.get("fatal_error") else "fetch"

    def after_relevance(self, state: dict) -> str:
        """Decision 2: enough RELEVANT postings? -> analyse | broaden and fetch again | stop."""
        if state.get("fatal_error"):
            return "failed"
        count = len(state.get("relevant_postings", []))
        if count >= self.settings.min_postings:
            return "enough"
        if state.get("retry_count", 0) < self.settings.max_broaden_retries:
            return "broaden"
        return "enough" if count > 0 else "failed"  # retries used up: continue with what we have
