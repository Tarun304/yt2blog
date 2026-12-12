"""Application errors with messages that are safe to show to users.

Internal details (library exceptions, status codes) are kept as the exception's cause via
`raise ... from exc`, so they reach the logs but never the user.
"""


class Yt2BlogError(Exception):
    """Base class for every error the application expects and can explain."""

    # Used when the code raising the error doesn't provide a more specific message.
    default_message = "Something went wrong while generating the blog post."

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.default_message)


class InvalidVideoURLError(Yt2BlogError):
    """The input is not a YouTube video URL or video ID we can recognise."""

    default_message = "This doesn't look like a valid YouTube video URL."


class VideoUnavailableError(Yt2BlogError):
    """The video doesn't exist, is private, or can't be played."""

    default_message = "This video is unavailable. It may be private, deleted or restricted."


class TranscriptUnavailableError(Yt2BlogError):
    """The video exists but has no transcript we can use."""

    default_message = "This video has no transcript available."


class YouTubeBlockedError(Yt2BlogError):
    """YouTube refused requests from this server, usually because it blocks cloud IP addresses."""

    default_message = "YouTube is blocking requests from this server. Try again later."


class YouTubeUnreachableError(Yt2BlogError):
    """YouTube couldn't be reached or failed, even after retrying."""

    default_message = "YouTube could not be reached. Try again in a moment."


class TranscriptServiceError(Yt2BlogError):
    """The fallback transcript service failed: invalid key, used-up credits or an outage."""

    default_message = "The transcript couldn't be fetched right now. Try again later."


class ResearchError(Yt2BlogError):
    """Web search failed (invalid key, exhausted credits or service down), so research can't run."""

    default_message = "Web research isn't available right now. Try again in a few minutes."


class GenerationError(Yt2BlogError):
    """Every configured LLM failed: outage, exhausted quota, or output that didn't fit the schema."""

    default_message = "The blog post couldn't be generated right now. Try again in a few minutes."
