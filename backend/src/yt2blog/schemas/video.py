"""Data shapes produced by the YouTube ingestion service."""

from functools import cached_property
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints

# YouTube video IDs are exactly 11 characters from this set.
VIDEO_ID_PATTERN = r"^[A-Za-z0-9_-]{11}$"

VideoId = Annotated[str, StringConstraints(pattern=VIDEO_ID_PATTERN)]


class VideoMetadata(BaseModel):
    """Basic information about a video, used for the blog header and attribution."""

    # Frozen: once created, data passed through the pipeline cannot be changed by accident.
    model_config = ConfigDict(frozen=True)

    video_id: VideoId
    title: str = Field(min_length=1)
    channel_name: str = Field(min_length=1)
    channel_url: HttpUrl | None = None
    thumbnail_url: HttpUrl | None = None

    @property
    def url(self) -> str:
        """Canonical watch URL for the video."""
        return f"https://www.youtube.com/watch?v={self.video_id}"


class TranscriptSegment(BaseModel):
    """One caption line and when it appears in the video."""

    model_config = ConfigDict(frozen=True)

    text: str
    # Seconds from the start of the video.
    start: float = Field(ge=0)
    duration: float = Field(ge=0)


class Transcript(BaseModel):
    """A video's transcript, kept as timed segments so later steps can cite or chunk it."""

    model_config = ConfigDict(frozen=True)

    video_id: VideoId
    # Language code such as "en" or "hi".
    language_code: str = Field(min_length=2)
    # True when YouTube generated the captions automatically rather than a person writing them.
    is_generated: bool
    # Original language code when YouTube machine-translated the captions; None otherwise.
    translated_from: str | None = None
    # A tuple instead of a list so the segments cannot be modified after creation.
    segments: tuple[TranscriptSegment, ...] = Field(min_length=1)

    @cached_property
    def text(self) -> str:
        """Full transcript as one string, built once on first access."""
        return " ".join(segment.text for segment in self.segments)
