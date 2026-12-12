"""Graph nodes. Each reads what it needs from the state and returns only the keys it writes."""

import time
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime
from loguru import logger

from yt2blog.errors import GenerationError
from yt2blog.pipeline.prompts import (
    PLAN_PROMPT,
    RESEARCH_PROMPT,
    WRITE_PROMPT,
    plan_prompt_inputs,
    research_prompt_inputs,
    write_prompt_inputs,
)
from yt2blog.pipeline.state import BlogState, PipelineContext
from yt2blog.schemas.blog import BlogDraft, BlogPlan, BlogPost, SeoMetadata
from yt2blog.schemas.video import VideoMetadata
from yt2blog.services.youtube import fetch_metadata, fetch_transcript, parse_video_id

# Web searches the planner may ask for per post, to protect the search quota.
MAX_SEARCHES = 8


def ingest_video(state: BlogState, runtime: Runtime[PipelineContext]) -> dict[str, Any]:
    """Validate the URL, then fetch the video's metadata and transcript."""
    logger.info("Step 1/5: fetching video details and transcript")
    context = runtime.context
    timeout = context.youtube_timeout_seconds
    video_id = parse_video_id(state["video_url"])
    metadata = fetch_metadata(video_id, timeout_seconds=timeout)
    transcript = fetch_transcript(
        video_id, timeout_seconds=timeout, supadata_api_key=context.supadata_api_key
    )
    return {"metadata": metadata, "transcript": transcript}


def _generate(llm: Runnable[Any, Any], inputs: Any, step: str) -> Any:
    """Call an LLM (or a prompt | LLM chain), turning any failure into a GenerationError.

    The LLM already includes the fallback model, so an error here means no model could answer.
    The original error is kept as the cause for the logs and traces.
    """
    try:
        return llm.invoke(inputs)
    except Exception as exc:
        raise GenerationError(f"Couldn't {step} right now. Try again in a few minutes.") from exc


def research(state: BlogState, runtime: Runtime[PipelineContext]) -> dict[str, Any]:
    """Ask the LLM, with the search tool bound, for all the web searches this post needs."""
    logger.info("Step 2/5: choosing what to research")
    chain = RESEARCH_PROMPT | runtime.context.researcher
    inputs = research_prompt_inputs(state["metadata"], state["transcript"], MAX_SEARCHES)
    request: AIMessage = _generate(chain, inputs, "research the topic")
    logger.info("Searching the web for: {}", [call["args"] for call in request.tool_calls])
    # The ToolNode runs these searches next and adds the results to the messages.
    return {"messages": [request]}


def plan_post(state: BlogState, runtime: Runtime[PipelineContext]) -> dict[str, Any]:
    """Plan the whole post from the transcript and the research."""
    logger.info("Step 3/5: planning the post")
    chain = PLAN_PROMPT | runtime.context.planner
    inputs = plan_prompt_inputs(state["metadata"], state["transcript"], state["messages"])
    plan: BlogPlan = _generate(chain, inputs, "plan the blog post")
    logger.info("Planned post: {!r}, {} sections", plan.title, len(plan.sections))
    return {"plan": plan}


def write_post(state: BlogState, runtime: Runtime[PipelineContext]) -> dict[str, Any]:
    """Write the whole post in one LLM call, following the plan."""
    logger.info("Step 4/5: writing the post")
    started = time.perf_counter()

    chain = WRITE_PROMPT | runtime.context.writer
    inputs = write_prompt_inputs(state["transcript"], state["plan"], state["messages"])
    draft: BlogDraft = _generate(chain, inputs, "write the blog post")

    logger.info(
        "Wrote post in {:.1f}s: {:,} words",
        time.perf_counter() - started,
        len(draft.article.split()),
    )
    return {"draft": draft}


def _escape_link_text(text: str) -> str:
    """Escape square brackets so titles like "[Official Video]" don't break a Markdown link."""
    return text.replace("[", r"\[").replace("]", r"\]")


def _credit_line(metadata: VideoMetadata) -> str:
    """One line crediting the source video and its channel."""
    video = f"[{_escape_link_text(metadata.title)}]({metadata.url})"
    channel = _escape_link_text(metadata.channel_name)
    if metadata.channel_url:
        channel = f"[{channel}]({metadata.channel_url})"
    return f"*Based on the video {video} by {channel}.*"


def build_post(metadata: VideoMetadata, plan: BlogPlan, draft: BlogDraft) -> BlogPost:
    """The finished post: the article with a credit line, and its SEO data kept separate."""
    markdown = f"{draft.article.strip()}\n\n---\n\n{_credit_line(metadata)}\n"
    seo = SeoMetadata(
        title=plan.title,
        meta_description=plan.meta_description,
        slug=plan.slug,
        keywords=[plan.focus_keyword, *plan.related_keywords],
    )
    return BlogPost(markdown=markdown, seo=seo)


def assemble(state: BlogState) -> dict[str, Any]:
    """Add the credit line and the SEO data to the written article. No LLM call."""
    logger.info("Step 5/5: assembling the post")
    return {"post": build_post(state["metadata"], state["plan"], state["draft"])}
