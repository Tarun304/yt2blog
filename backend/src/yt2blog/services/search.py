"""Web search tool for the research step, built on the official langchain-tavily integration."""

from typing import Any

from langchain_tavily import TavilySearch

from yt2blog.config import Settings
from yt2blog.errors import ResearchError

# Results per search: enough sources to cross-check a claim without flooding the prompt.
MAX_RESULTS = 5


class StrictTavilySearch(TavilySearch):
    """TavilySearch that raises when the search service fails.

    The base tool returns failures such as an invalid key or exhausted credits as an
    {"error": ...} result, which the agent would read as an ordinary answer and continue
    without research. Research is mandatory here, so those failures stop the run instead.
    "No results" for a query is still returned to the agent so it can try another query.
    """

    def _run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result: dict[str, Any] = super()._run(*args, **kwargs)
        if "error" in result:
            raise ResearchError() from result["error"]
        return result


def build_search_tool(settings: Settings) -> TavilySearch:
    """Create the search tool the planner calls while it researches the video's topic."""
    return StrictTavilySearch(
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
        max_results=MAX_RESULTS,
        # One credit per search; deeper modes cost more and aren't needed to check claims.
        search_depth="basic",
        # Real sources only, not Tavily's own AI-written summary.
        include_answer=False,
    )
