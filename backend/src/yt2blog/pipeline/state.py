"""State and dependencies for the blog pipeline graph."""

from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, Self, TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AnyMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph.message import add_messages
from pydantic import SecretStr

from yt2blog.config import Settings
from yt2blog.schemas.blog import BlogDraft, BlogPlan, BlogPost
from yt2blog.schemas.video import Transcript, VideoMetadata
from yt2blog.services.llm import (
    CallLimits,
    build_chat_models,
    with_required_tools,
    with_structured_output,
)


class PipelineInput(TypedDict):
    """What a run starts with."""

    video_url: str


class PipelineOutput(TypedDict):
    """What a run returns to its caller (the CLI now, the API later)."""

    post: BlogPost


class BlogState(TypedDict):
    """Everything the nodes read and write during one run.

    Keys other than `video_url` are NotRequired because they don't exist until the node
    that produces them has run.
    """

    video_url: str
    # Written by ingest_video.
    metadata: NotRequired[VideoMetadata]
    transcript: NotRequired[Transcript]
    # Written by research and the ToolNode: the search requests and their results.
    messages: NotRequired[Annotated[list[AnyMessage], add_messages]]
    # Written by plan_post.
    plan: NotRequired[BlogPlan]
    # Written by write_post.
    draft: NotRequired[BlogDraft]
    # Written by assemble.
    post: NotRequired[BlogPost]


@dataclass(frozen=True)
class PipelineContext:
    """Dependencies the nodes use, built once at startup and passed to every run.

    Tests build it directly with fake runnables, so no test calls a real LLM.
    """

    # Answers with web search requests.
    researcher: Runnable[LanguageModelInput, Any]
    # Answers with a BlogPlan.
    planner: Runnable[LanguageModelInput, Any]
    # Answers with a BlogDraft.
    writer: Runnable[LanguageModelInput, Any]
    youtube_timeout_seconds: float
    # Used for transcripts when YouTube blocks this server; None turns the fallback off.
    supadata_api_key: SecretStr | None = None

    @classmethod
    def from_settings(cls, settings: Settings, search: BaseTool) -> Self:
        """Build the real dependencies: chat models with fallback, bound to the tool and schemas."""
        models = build_chat_models(settings)
        limits = CallLimits.from_settings(settings)
        return cls(
            researcher=with_required_tools(models, [search], limits),
            planner=with_structured_output(models, BlogPlan, limits),
            writer=with_structured_output(models, BlogDraft, limits),
            youtube_timeout_seconds=settings.http_timeout_seconds,
            supadata_api_key=settings.supadata_api_key,
        )
