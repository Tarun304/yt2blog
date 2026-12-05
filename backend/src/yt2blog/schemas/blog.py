"""The blog plan and draft the LLMs return, and the finished post the pipeline returns.

Field descriptions are sent to the model as part of the schema, so they are written as
instructions. Lengths and counts are guidance in the descriptions, not hard limits: with
JSON-schema output the model enforces hard limits by cutting text off mid-sentence.
"""

from pydantic import BaseModel, ConfigDict, Field

# Lowercase words joined by single hyphens, e.g. "python-decorators-explained".
SLUG_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"


class SectionPlan(BaseModel):
    """One H2 section of the post."""

    model_config = ConfigDict(frozen=True)

    heading: str = Field(
        description=(
            "H2 heading for this section: short and plain, in sentence case, the way a person "
            "would write it. Use a keyword only where it reads naturally."
        ),
    )
    key_points: list[str] = Field(
        description=(
            "The concrete material this section uses: facts, numbers, examples and steps from "
            "the transcript and the research, with the source URL for anything from the research."
        ),
    )


class BlogPlan(BaseModel):
    """The SEO metadata and outline of the post, decided before any writing."""

    model_config = ConfigDict(frozen=True)

    focus_keyword: str = Field(
        description=(
            "The main search phrase (usually 2-4 words) a reader would type to find this "
            "post. Base it on the content, not on the video title alone."
        ),
    )
    related_keywords: list[str] = Field(
        description="3-5 related search phrases and synonyms to use naturally in the post.",
    )
    title: str = Field(
        description=(
            "SEO title, ideally 50-60 characters, with the focus keyword near the start. "
            "Accurate, specific and engaging; no clickbait."
        ),
    )
    slug: str = Field(
        pattern=SLUG_PATTERN,
        description=(
            "URL slug: 3-6 lowercase words joined by hyphens, containing the focus keyword, "
            "without filler words such as 'the', 'a' or 'and'."
        ),
    )
    meta_description: str = Field(
        description=(
            "Search-result snippet, ideally 140-160 characters. Includes the focus keyword "
            "and tells the reader what they will get from the post."
        ),
    )
    audience: str = Field(
        description="Who the post is for, e.g. 'beginner Python developers'.",
    )
    angle: str = Field(
        description=(
            "One sentence: the idea that runs through the whole post and makes it worth "
            "reading. Every section serves it."
        ),
    )
    introduction: list[str] = Field(
        description="The hook (a specific fact, question or situation) and what the post covers.",
    )
    sections: list[SectionPlan] = Field(
        description="Body sections, one idea each, in the order a reader should meet them.",
    )
    conclusion: SectionPlan = Field(
        description="The closing section: a heading that fits the post and the takeaway.",
    )


class BlogDraft(BaseModel):
    """The written post, as one connected piece of writing."""

    model_config = ConfigDict(frozen=True)

    article: str = Field(
        description=(
            "The complete post in Markdown: the title as a level-1 heading, the introduction, "
            "every planned section as a level-2 heading, and the conclusion."
        ),
    )


class SeoMetadata(BaseModel):
    """What a blog platform needs besides the article: the search-result title and snippet."""

    model_config = ConfigDict(frozen=True)

    title: str
    meta_description: str
    slug: str
    keywords: list[str]


class BlogPost(BaseModel):
    """The finished result of one run: the article and its SEO data, kept separate."""

    model_config = ConfigDict(frozen=True)

    markdown: str
    seo: SeoMetadata
