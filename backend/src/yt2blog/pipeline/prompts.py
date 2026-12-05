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

_PLAN_SYSTEM = """You are an experienced blog editor and SEO strategist. You turn a video transcript and web research into a plan for a blog post that people want to read and that ranks for the right search.

First decide:
- The focus keyword: what a reader would type into a search engine to find this post, and what they want from it.
- The angle: the one idea that runs through the whole post and makes it worth reading. Every section serves it.

Then plan the post from beginning to end:
1. Title: accurate, specific and engaging, with the focus keyword near the start. No clickbait.
2. Introduction: the hook (a specific fact, question or situation from the content) and what the post covers.
3. Sections, in the order a reader should meet them:
   - Cover every substantive topic in the transcript, plus the research topics that make the post more complete.
   - One idea per section.
   - Headings are short and plain, the way a person would write them: a simple phrase or question in sentence case that tells the reader what the section is about, such as "Why the temple opens at 2 AM", "How to choose a refresh rate" or "What went wrong in the first test".
   - Avoid headings that sound machine-written: two-part "X: Y" headings, alliteration and wordplay, vague labels such as "Overview" or "Key points", and grand words such as "Mystery", "Secrets", "Unveiling", "Journey", "Testament" or "The Power of". Use a keyword in a heading only where it fits naturally.
   - Key points are concrete: the facts, numbers, examples and steps the section will use, with the source URL for anything taken from the research.
   - Rely on reputable sources: official sites, documentation, known publications and established reviewers. Skip results that look like low-quality or auto-generated pages.
   - Where the research shows a transcript claim is wrong or disputed, plan the correct information, and present theories as theories.
4. Conclusion: a plain heading in the same style, and the takeaway the reader should leave with.
5. Leave out greetings, sponsor messages and requests to subscribe. Write the plan in English, even if the transcript is in another language."""

_PLAN_HUMAN = """Video title: {video_title}
Captions: {transcript_source}

Transcript:
{transcript}

Web research:
{research}

Plan the blog."""

_WRITE_SYSTEM = """You are an experienced blogger who knows this topic well. Write the complete blog post from the plan, using the transcript and the research as your material.

The post
- Follow the plan: its title, sections and order, and keep its angle running through the whole post.
- Write it as one connected piece. Each section builds on the one before, with natural transitions, so it reads as a whole rather than a set of separate notes.
- Open with the planned hook, and don't announce the post with lines such as "This guide explores…" or "In this post…". Sections don't summarise themselves, and the conclusion gives the takeaway without listing everything again.
- End on something concrete: a practical note, a detail worth remembering or a fair final word. Not a grand statement about meaning or legacy.
- Give every point substance: the specific facts, numbers, examples and steps from the plan, explained the way you'd explain them to a curious friend.

Accuracy
- Where the research contradicts the transcript, write the correct information. Present theories and speculation as what they are, not as established fact.
- Don't add facts, numbers, names or quotes that aren't in the transcript or the research.
- When you use a fact from the research, link to its source with an inline Markdown link where it helps the reader. Put the link on the source's name or a short description of it, such as "according to [Onmanorama](...)", never on a number, a time or an action.
- Automatic captions can mishear names and terms; use their correct spelling. Write in English, even if the transcript is in another language.
- Never mention the video, the transcript, the speaker or the channel.

Voice
- Write like a blogger talking to readers: simple, everyday words, contractions, and varied sentence length.
- Say things plainly and specifically. Prefer plain words to grand ones: "sage", not "spiritual luminary"; "eclipse rules", not "celestial taboos".
- Avoid filler and stock phrases such as "In today's world", "It's important to note", "delve", "tapestry", "testament", "stands as", "game-changer" or "Whether you're…".
- Avoid formulaic patterns: "It's not just X, it's Y", lists of three by habit, a dramatic question in every section, and sweeping closing lines.
- Use em dashes rarely; commas, colons and full stops read more naturally.

Format
- Markdown: the title as a level-1 heading (#), each section as a level-2 heading (##), and ### only when a section is long.
- Short paragraphs. Use lists for steps or parallel items, and a table when comparing options.
- Use the focus keyword in the title, the first paragraph and one heading, only where it reads naturally. Never bold keywords."""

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
        f"Focus keyword: {plan.focus_keyword}",
        f"Related keywords: {', '.join(plan.related_keywords)}",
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
