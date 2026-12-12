"""Tests for the blog pipeline graph. YouTube, the LLMs and search are faked; nothing touches the network."""

from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool
from pydantic import SecretStr

from yt2blog.errors import (
    GenerationError,
    InvalidVideoURLError,
    ResearchError,
    VideoUnavailableError,
)
from yt2blog.pipeline import nodes
from yt2blog.pipeline.graph import build_graph, generate_blog
from yt2blog.pipeline.nodes import build_post
from yt2blog.pipeline.state import PipelineContext
from yt2blog.schemas.blog import BlogDraft, BlogPlan, BlogPost, SectionPlan
from yt2blog.schemas.video import Transcript, TranscriptSegment, VideoMetadata

VIDEO_ID = "abcDEF12345"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"
TIMEOUT = 7.0

METADATA = VideoMetadata(
    video_id=VIDEO_ID,
    title="Python Dictionaries [Full Course]",
    channel_name="Code Channel",
    channel_url="https://www.youtube.com/@codechannel",
)
TRANSCRIPT = Transcript(
    video_id=VIDEO_ID,
    language_code="en",
    is_generated=False,
    segments=(
        TranscriptSegment(text="Dictionaries map keys to values.", start=0.0, duration=2.0),
        TranscriptSegment(text="Lookups are fast because of hashing.", start=2.0, duration=2.0),
    ),
)
PLAN = BlogPlan(
    focus_keyword="python dictionaries",
    related_keywords=["dict methods", "key value pairs", "hash table"],
    title='Python Dictionaries: "Fast" Key-Value Lookups Explained',
    slug="python-dictionaries-explained",
    meta_description=(
        "Learn how Python dictionaries map keys to values and why lookups are fast, "
        "with clear examples you can use today."
    ),
    audience="beginner Python developers",
    angle="Dictionaries are fast because of hashing, and that changes how you use them.",
    introduction=["why dictionaries matter"],
    sections=[
        SectionPlan(heading="How Dictionaries Store Data", key_points=["keys map to values"]),
        SectionPlan(heading="Why Lookups Are Fast", key_points=["hashing"]),
        SectionPlan(heading="Common Dictionary Methods", key_points=["get, items, keys"]),
    ],
    conclusion=SectionPlan(heading="Where to Use Dictionaries", key_points=["fast lookups"]),
)
DRAFT = BlogDraft(
    article=(
        f"# {PLAN.title}\n\nPython dictionaries are one of the most useful data structures.\n\n"
        + "".join(
            f"## {section.heading}\n\nBody of {section.heading}.\n\n" for section in PLAN.sections
        )
        + f"## {PLAN.conclusion.heading}\n\nDictionaries give you fast, readable lookups.\n"
    ),
)

SEARCH_RESULT = {
    "title": "Hash table - Wikipedia",
    "url": "https://en.wikipedia.org/wiki/Hash_table",
    "content": "A hash table maps keys to values using a hash function.",
}
SEARCH_RESULTS = {"query": "python dict hashing", "results": [SEARCH_RESULT]}


def research_request(*queries: str) -> AIMessage:
    """What the researcher returns: one search tool call per query."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "tavily_search", "args": {"query": query}, "id": f"call_{index}"}
            for index, query in enumerate(queries)
        ],
    )


class FakeSearch:
    """A search tool that records each query and answers with preset results or an error."""

    def __init__(self, outcome: Any = SEARCH_RESULTS) -> None:
        self.outcome = outcome
        self.queries: list[str] = []

    def as_tool(self) -> BaseTool:
        @tool("tavily_search")
        def search(query: str) -> Any:
            """Fake web search."""
            self.queries.append(query)
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

        return search


class FakeLLM:
    """Records the text of every prompt it receives and answers with a preset result or error."""

    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.prompts: list[str] = []

    def answer(self, prompt: LanguageModelInput) -> Any:
        # Every node passes a formatted prompt; store its text for assertions.
        assert isinstance(prompt, PromptValue)
        self.prompts.append(prompt.to_string())
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def youtube_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, float]]:
    """Replace the YouTube service with fakes; returns a log of (function, video_id, timeout)."""
    calls: list[tuple[str, str, float]] = []

    def fake_metadata(video_id: str, *, timeout_seconds: float) -> VideoMetadata:
        calls.append(("metadata", video_id, timeout_seconds))
        return METADATA

    def fake_transcript(
        video_id: str, *, timeout_seconds: float, supadata_api_key: SecretStr | None
    ) -> Transcript:
        calls.append(("transcript", video_id, timeout_seconds))
        return TRANSCRIPT

    # Patch the names the nodes module imported, which are the ones it actually calls.
    monkeypatch.setattr(nodes, "fetch_metadata", fake_metadata)
    monkeypatch.setattr(nodes, "fetch_transcript", fake_transcript)
    return calls


def run_pipeline(
    researcher: FakeLLM | None = None,
    planner: FakeLLM | None = None,
    writer: FakeLLM | None = None,
    search: FakeSearch | None = None,
    video_url: str = VIDEO_URL,
) -> BlogPost:
    """Build the graph with a fake search tool and run it with fake LLMs."""
    researcher = researcher or FakeLLM(research_request("python dict hashing"))
    planner = planner or FakeLLM(PLAN)
    writer = writer or FakeLLM(DRAFT)
    search = search or FakeSearch()
    context = PipelineContext(
        researcher=RunnableLambda(researcher.answer),
        planner=RunnableLambda(planner.answer),
        writer=RunnableLambda(writer.answer),
        youtube_timeout_seconds=TIMEOUT,
    )
    return generate_blog(build_graph(search.as_tool()), video_url, context)


# Full runs


def test_pipeline_produces_the_finished_post(youtube_calls: list[tuple[str, str, float]]) -> None:
    """A URL goes in; the written article with a credit line comes out, plus its SEO data."""
    post = run_pipeline()

    # The article is exactly what the writer wrote, followed by the credit line.
    assert post.markdown.startswith(DRAFT.article.strip())
    assert post.markdown.rstrip().endswith(
        "*Based on the video [Python Dictionaries \\[Full Course\\]]"
        f"(https://www.youtube.com/watch?v={VIDEO_ID}) "
        "by [Code Channel](https://www.youtube.com/@codechannel).*"
    )


def test_youtube_is_called_with_the_parsed_id_and_context_timeout(
    youtube_calls: list[tuple[str, str, float]],
) -> None:
    """Ingestion receives the video ID from the URL and the timeout from the context."""
    run_pipeline()

    assert youtube_calls == [("metadata", VIDEO_ID, TIMEOUT), ("transcript", VIDEO_ID, TIMEOUT)]


def test_each_llm_is_called_once_with_the_right_inputs(
    youtube_calls: list[tuple[str, str, float]],
) -> None:
    """Research, plan and write each make one call, each with the inputs it needs."""
    researcher, planner, writer = (
        FakeLLM(research_request("hashing")),
        FakeLLM(PLAN),
        FakeLLM(DRAFT),
    )

    run_pipeline(researcher, planner, writer)

    assert [len(llm.prompts) for llm in (researcher, planner, writer)] == [1, 1, 1]
    assert METADATA.title in researcher.prompts[0]
    assert TRANSCRIPT.text in researcher.prompts[0]
    assert TRANSCRIPT.text in planner.prompts[0]
    assert TRANSCRIPT.text in writer.prompts[0]
    # The plan reaches the writer as readable lines, one heading per line.
    assert f"\n1. {PLAN.sections[0].heading}\n" in writer.prompts[0]
    # The writer keeps the plan's angle in view.
    assert PLAN.angle in writer.prompts[0]
    # The writer never sees the video's title or channel, so the post can't mention them.
    assert METADATA.title not in writer.prompts[0]
    assert METADATA.channel_name not in writer.prompts[0]
    # Keywords are SEO metadata only, so the writer can't force them into the text.
    assert "Focus keyword:" not in writer.prompts[0]
    assert "Related keywords:" not in writer.prompts[0]


# Research


def test_requested_searches_run_and_reach_the_planner_and_writer(
    youtube_calls: list[tuple[str, str, float]],
) -> None:
    """The ToolNode runs every requested search; the results reach the planner and the writer."""
    researcher = FakeLLM(research_request("python dict hashing", "dict lookup complexity"))
    search, planner, writer = FakeSearch(), FakeLLM(PLAN), FakeLLM(DRAFT)

    run_pipeline(researcher, planner, writer, search)

    assert search.queries == ["python dict hashing", "dict lookup complexity"]
    assert SEARCH_RESULT["url"] in planner.prompts[0]
    assert SEARCH_RESULT["url"] in writer.prompts[0]


def test_search_service_failure_stops_the_run(
    youtube_calls: list[tuple[str, str, float]],
) -> None:
    """If the search service fails, the run stops instead of planning without research."""
    planner = FakeLLM(PLAN)

    with pytest.raises(ResearchError):
        run_pipeline(planner=planner, search=FakeSearch(outcome=ResearchError()))

    assert planner.prompts == []


# Failures


def test_invalid_url_stops_before_any_network_or_llm_call(
    youtube_calls: list[tuple[str, str, float]],
) -> None:
    """A bad URL fails immediately: no YouTube request, no LLM request."""
    researcher = FakeLLM(research_request("hashing"))

    with pytest.raises(InvalidVideoURLError):
        run_pipeline(researcher, video_url="https://example.com/video")

    assert youtube_calls == []
    assert researcher.prompts == []


def test_youtube_failure_stops_before_any_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the video can't be fetched, no LLM quota is spent."""

    def unavailable(video_id: str, *, timeout_seconds: float) -> VideoMetadata:
        raise VideoUnavailableError()

    monkeypatch.setattr(nodes, "fetch_metadata", unavailable)
    researcher = FakeLLM(research_request("hashing"))

    with pytest.raises(VideoUnavailableError):
        run_pipeline(researcher)

    assert researcher.prompts == []


@pytest.mark.parametrize(
    ("failing", "step"),
    [
        ("researcher", "research the topic"),
        ("planner", "plan the blog post"),
        ("writer", "write the blog post"),
    ],
)
def test_llm_failure_becomes_generation_error(
    youtube_calls: list[tuple[str, str, float]], failing: str, step: str
) -> None:
    """When every model fails at a step, the user gets a clear error naming that step."""
    provider_error = RuntimeError("quota exceeded")

    with pytest.raises(GenerationError, match=step) as error:
        llms: dict[str, Any] = {failing: FakeLLM(provider_error)}
        run_pipeline(**llms)

    # The provider's own error is kept as the cause for the logs.
    assert error.value.__cause__ is provider_error


# The finished post


def test_seo_data_comes_from_the_plan_and_stays_out_of_the_article() -> None:
    """The SEO fields are returned separately, so the article holds only what readers see."""
    post = build_post(METADATA, PLAN, DRAFT)

    assert post.seo.title == PLAN.title
    assert post.seo.meta_description == PLAN.meta_description
    assert post.seo.slug == PLAN.slug
    assert post.seo.keywords == [PLAN.focus_keyword, *PLAN.related_keywords]
    assert PLAN.meta_description not in post.markdown
    assert not post.markdown.startswith("---")


def test_credit_line_without_channel_url_uses_plain_channel_name() -> None:
    """If oEmbed gave no channel link, the channel is credited by name only."""
    metadata = METADATA.model_copy(update={"channel_url": None})

    post = build_post(metadata, PLAN, DRAFT)

    assert post.markdown.rstrip().endswith("by Code Channel.*")


def test_non_english_transcript_is_flagged_to_every_llm(
    monkeypatch: pytest.MonkeyPatch, youtube_calls: list[tuple[str, str, float]]
) -> None:
    """A Hindi transcript is labelled as such, so the models know to work in English."""
    hindi = TRANSCRIPT.model_copy(update={"language_code": "hi", "is_generated": True})
    monkeypatch.setattr(nodes, "fetch_transcript", lambda video_id, **kwargs: hindi)
    researcher, planner, writer = (
        FakeLLM(research_request("hashing")),
        FakeLLM(PLAN),
        FakeLLM(DRAFT),
    )

    run_pipeline(researcher, planner, writer)

    label = "automatic captions in language 'hi', not English"
    assert all(label in llm.prompts[0] for llm in (researcher, planner, writer))
