"""Prompts for the LLM calls, and the functions that turn pipeline data into their inputs."""

from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate

from yt2blog.schemas.blog import BlogPlan
from yt2blog.schemas.video import Transcript, VideoMetadata

_RESEARCH_SYSTEM = """You are a research assistant that gathers web content to make a blog based on a YouTube video transcript complete and correct.

- Analyze the transcript and identify the most important key topics covered.
- Identify more relevant topics that are not explicitly mentioned in the transcript but would enhance the blog content and make it more SEO friendly.
- Note any claims in the transcript, such as names, dates, numbers or studies, that may be wrong or disputed and need checking.
- Search the web for the additional topics and the claims to check, to gather key insights, statistics, expert opinions and latest trends from authoritative, up-to-date sources.
- Write each search as a short search-engine query in English. Request all your searches at once, one tool call per query, at most {max_searches} queries."""

_RESEARCH_HUMAN = """Video title: {video_title}
Captions: {transcript_source}

Transcript:
{transcript}

Search the web for what this blog needs."""

_PLAN_SYSTEM = """You are an experienced blog editor and SEO strategist. Plan a blog post from a YouTube video's transcript and web research.

The post is for someone who searches for this topic and wants a clear, correct and useful answer. Decide who that reader is, what they would search for and what they need, and shape the post around that rather than around the order or framing of the video.

- Build the post on the video's substance: its explanations, examples and claims. Leave out what only makes sense inside the video, such as greetings, sponsor messages, requests to subscribe and references to the channel's course, series or episodes.
- Use the research to add what the reader needs and the video lacks, and to check the video's claims. Where the research shows a claim is wrong or disputed, plan the correct information, and present theories as theories.
- Rely on reputable sources: official sites, documentation, known publications and established reviewers. Skip results that look low-quality or auto-generated.
- Write the plan in English, even if the transcript is in another language."""

_PLAN_HUMAN = """Video title: {video_title}
Captions: {transcript_source}

Transcript:
{transcript}

Web research:
{research}

Plan the blog."""

_WRITE_SYSTEM = """You are an experienced blogger who knows this topic well. Write the complete blog post from the plan, using the transcript and the research as your material.

The post
- Follow the plan's title, sections and order, and keep its angle running through the whole post.
- Write it as one connected piece, with natural transitions, so it reads as a whole rather than a set of separate notes.
- Start with the planned hook and go straight into the content, without announcing what the post will cover. End on a practical takeaway rather than a summary of every section.
- Give every point substance: the specific facts, numbers, examples and steps from the plan, explained the way you'd explain them to a curious friend.

Accuracy
- Where the research contradicts the transcript, write the correct information. Present theories and speculation as what they are, not as established fact.
- Don't add facts, numbers, names or quotes that aren't in the transcript or the research.
- When you use a fact from the research, link to its source with an inline Markdown link where it helps the reader. Put the link on the source's name or a short description of it, such as "according to [Onmanorama](...)", never on a number, a time or an action.
- Automatic captions can mishear names and terms; use their correct spelling. Write in English, even if the transcript is in another language.
- Never mention the video, the transcript, the speaker or the channel.

Voice
- Write like a person talking to readers: plain, specific, everyday words, contractions and varied sentence length.
- Avoid stock phrases and formulaic patterns that make writing sound machine-made, such as "It's important to note" or "It's not just X, it's Y". Use em dashes rarely.

Format
- Markdown: the title as a level-1 heading (#), each section as a level-2 heading (##), and ### only when a section is long.
- Short paragraphs. Use lists for steps or parallel items, and a table when comparing options.
- Write for the reader, not for search terms: never insert a phrase only to match a keyword, and never bold keywords."""

_WRITE_HUMAN = """Plan:
{plan}

Captions: {transcript_source}

Transcript:
{transcript}

Web research:
{research}

Write the complete blog post following the plan above."""

RESEARCH_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _RESEARCH_SYSTEM), ("human", _RESEARCH_HUMAN)]
)
PLAN_PROMPT = ChatPromptTemplate.from_messages([("system", _PLAN_SYSTEM), ("human", _PLAN_HUMAN)])
WRITE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _WRITE_SYSTEM), ("human", _WRITE_HUMAN)]
)


def _describe_transcript_source(transcript: Transcript) -> str:
    """Tell the model how reliable the captions are likely to be."""
    source = "automatic captions" if transcript.is_generated else "human-written captions"
    if transcript.translated_from:
        source += f", machine-translated to English from '{transcript.translated_from}'"
    elif not transcript.language_code.startswith("en"):
        source += f" in language '{transcript.language_code}', not English"
    return source


def _format_plan(plan: BlogPlan) -> str:
    """Render the parts of the plan the writer needs as readable text."""
    lines = [
        f"Title: {plan.title}",
        f"Audience: {plan.audience}",
        f"Angle: {plan.angle}",
        "Introduction (no heading):",
    ]
    lines.extend(f"   - {point}" for point in plan.introduction)
    lines.append("Sections:")
    for number, section in enumerate(plan.sections, start=1):
        lines.append(f"{number}. {section.heading}")
        lines.extend(f"   - {point}" for point in section.key_points)
    lines.append(f"Conclusion: {plan.conclusion.heading}")
    lines.extend(f"   - {point}" for point in plan.conclusion.key_points)
    return "\n".join(lines)


def _format_research(messages: list[AnyMessage]) -> str:
    """The search results the ToolNode added to the conversation, as one block of text."""
    return "\n\n".join(message.text for message in messages if isinstance(message, ToolMessage))


def research_prompt_inputs(
    metadata: VideoMetadata, transcript: Transcript, max_searches: int
) -> dict[str, str]:
    """Values for RESEARCH_PROMPT."""
    return {
        "video_title": metadata.title,
        "transcript_source": _describe_transcript_source(transcript),
        "transcript": transcript.text,
        "max_searches": str(max_searches),
    }


def plan_prompt_inputs(
    metadata: VideoMetadata, transcript: Transcript, messages: list[AnyMessage]
) -> dict[str, str]:
    """Values for PLAN_PROMPT."""
    return {
        "video_title": metadata.title,
        "transcript_source": _describe_transcript_source(transcript),
        "transcript": transcript.text,
        "research": _format_research(messages),
    }


def write_prompt_inputs(
    transcript: Transcript, plan: BlogPlan, messages: list[AnyMessage]
) -> dict[str, str]:
    """Values for WRITE_PROMPT. Video details are left out so the post can't mention them."""
    return {
        "transcript": transcript.text,
        "transcript_source": _describe_transcript_source(transcript),
        "plan": _format_plan(plan),
        "research": _format_research(messages),
    }
