"""Tests for the research search tool. Tavily's HTTP call is faked; no credits are spent."""

from typing import Any

import pytest
from langchain_tavily._utilities import TavilySearchAPIWrapper

from yt2blog.config import Settings
from yt2blog.errors import ResearchError
from yt2blog.services.search import MAX_RESULTS, StrictTavilySearch, build_search_tool

TAVILY_TEST_KEY = "test-tavily-key"

RESULTS = {
    "query": "vaimanika shastra origin",
    "results": [
        {
            "title": "Vaimanika Shastra",
            "url": "https://example.org/vaimanika-shastra",
            "content": "An early 20th-century Sanskrit text on aeronautics.",
            "score": 0.9,
        }
    ],
}


@pytest.fixture
def tool() -> StrictTavilySearch:
    """The search tool as the application builds it, with a fake key."""
    settings = Settings(
        _env_file=None,
        llm_provider="google_genai",
        llm_model="test-model",
        gemini_api_key="test-gemini-key",
        tavily_api_key=TAVILY_TEST_KEY,
    )
    search = build_search_tool(settings)
    assert isinstance(search, StrictTavilySearch)
    return search


def fake_tavily(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> None:
    """Replace Tavily's HTTP call with one that returns `outcome` or raises it."""

    def raw_results(self: TavilySearchAPIWrapper, **kwargs: Any) -> Any:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(TavilySearchAPIWrapper, "raw_results", raw_results)


def test_tool_is_configured_from_settings(tool: StrictTavilySearch) -> None:
    """Five results, the cheapest search depth, no AI answer, and the key from settings."""
    assert tool.max_results == MAX_RESULTS == 5
    assert tool.search_depth == "basic"
    assert tool.include_answer is False
    assert tool.api_wrapper.tavily_api_key.get_secret_value() == TAVILY_TEST_KEY


def test_successful_search_returns_tavily_results(
    tool: StrictTavilySearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results pass through unchanged to the agent."""
    fake_tavily(monkeypatch, RESULTS)

    assert tool.invoke({"query": "vaimanika shastra origin"}) == RESULTS


def test_service_failure_stops_the_run(
    tool: StrictTavilySearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid key or exhausted credits raises instead of being handed to the agent."""
    tavily_error = ValueError("Error 401: Unauthorized: missing or invalid API key.")
    fake_tavily(monkeypatch, tavily_error)

    with pytest.raises(ResearchError) as error:
        tool.invoke({"query": "anything"})

    # Tavily's own error is kept as the cause for the logs.
    assert error.value.__cause__ is tavily_error


def test_no_results_is_returned_to_the_agent(
    tool: StrictTavilySearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty search isn't a failure: the agent gets a message and can try another query."""
    fake_tavily(monkeypatch, {"query": "obscure", "results": []})

    answer = tool.invoke({"query": "obscure"})

    assert "No search results found" in answer
