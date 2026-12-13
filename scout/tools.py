"""The jobs API exposed to the LLM as a LangChain @tool.

The tool never raises: it returns {"error": ...} so the graph can record the failure and
decide what to do (retry, broaden, or stop honestly).
"""
from typing import Any

from langchain_core.tools import tool

from .adzuna_client import AdzunaClient, AdzunaError, normalize_job


def make_search_tool(client: AdzunaClient):
    """Factory so tests can inject a fake client."""

    @tool
    def search_jobs(
        country: str,
        what: str,
        where: str = "",
        max_days_old: int = 30,
        results_per_page: int = 50,
        pages: int = 1,
    ) -> dict[str, Any]:
        """Search real, current job postings on Adzuna.

        Args:
            country: Two-letter lowercase country code, e.g. 'in', 'us', 'gb'.
            what: Job title keywords to search for, e.g. 'data analyst'.
            where: City or region, or empty for the whole country.
            max_days_old: Only return postings newer than this many days.
            results_per_page: Postings per page (max 50).
            pages: How many pages to fetch (1-3).

        Returns a dict with 'postings' (list), 'total_count' (matches on Adzuna),
        'pages_fetched', and 'error' / 'error_type' (null when the call succeeded).
        """
        postings: list[dict[str, Any]] = []
        total = 0
        fetched = 0
        error = None
        error_type = None
        pages = max(1, min(int(pages), 3))
        per_page = max(1, min(int(results_per_page), 50))
        for page in range(1, pages + 1):
            try:
                data = client.search(country, what, where, page=page, results_per_page=per_page, max_days_old=max_days_old)
            except AdzunaError as exc:
                error, error_type = str(exc), exc.error_type
                break
            fetched += 1
            results = data.get("results") or []
            total = max(total, int(data.get("count") or 0))
            # Country comes from the request that produced these results (client echoes what it sent).
            request_country = str(data.get("_request_country") or "")
            postings.extend(normalize_job(r, source_query=what, source_country=request_country) for r in results)
            if len(results) < per_page:  # last page reached
                break
        return {
            "postings": postings,
            "total_count": total,
            "pages_fetched": fetched,
            "error": error,
            "error_type": error_type,
        }

    return search_jobs
