from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import tempfile

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import IpBlocked, RequestBlocked
from yt_dlp import YoutubeDL

logger = logging.getLogger(__name__)


@dataclass
class _FallbackSegment:
    text: str
    start: float
    duration: float


class _FallbackTranscript:
    def __init__(self, segments: list[_FallbackSegment], language: str, is_generated: bool):
        self._segments = segments
        self.language = language
        self.is_generated = is_generated

    def __iter__(self):
        return iter(self._segments)

    def __len__(self) -> int:
        return len(self._segments)


def _fetch_transcript_via_ytdlp(
    video_id: str,
    languages: tuple[str, ...] = ("en",),
) -> _FallbackTranscript:
    """Fallback transcript fetcher using yt-dlp when youtube-transcript-api is IP-blocked."""

    video_url = f"https://www.youtube.com/watch?v={video_id}"
    lang_list = list(languages)

    with tempfile.TemporaryDirectory() as tmpdir:
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": lang_list,
            "subtitlesformat": "json3",
            "outtmpl": str(Path(tmpdir) / "%(id)s.%(ext)s"),
        }

        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=True)

        manual_subs = info.get("subtitles") or {}
        auto_subs = info.get("automatic_captions") or {}
        is_generated = not any(lang in manual_subs for lang in lang_list)
        if not is_generated:
            lang_used = next(lang for lang in lang_list if lang in manual_subs)
        elif any(lang in auto_subs for lang in lang_list):
            lang_used = next(lang for lang in lang_list if lang in auto_subs)
        else:
            raise RuntimeError("YouTube is blocking requests from your IP; no English subtitles found via yt-dlp.")

        sub_files = list(Path(tmpdir).glob(f"{video_id}*.json3"))
        if not sub_files:
            raise RuntimeError("YouTube is blocking requests from your IP; yt-dlp did not download subtitles.")

        data = json.loads(sub_files[0].read_text(encoding="utf-8"))
        segments: list[_FallbackSegment] = []
        for event in data.get("events") or []:
            segs = event.get("segs")
            if not segs:
                continue
            text = "".join(s.get("utf8", "") for s in segs).strip()
            if not text:
                continue
            start_ms = event.get("tStartMs", 0)
            dur_ms = event.get("dDurationMs", 0)
            segments.append(
                _FallbackSegment(
                    text=text,
                    start=max(0.0, start_ms / 1000.0),
                    duration=max(0.0, dur_ms / 1000.0),
                )
            )

        if not segments:
            raise RuntimeError("YouTube is blocking requests from your IP; yt-dlp returned empty subtitles.")

        logger.info(
            "Transcript fetched via yt-dlp fallback. Language: %s | Generated: %s | Segments: %s",
            lang_used,
            is_generated,
            len(segments),
        )
        return _FallbackTranscript(
            segments=segments,
            language="English" if lang_used.startswith("en") else lang_used,
            is_generated=is_generated,
        )


def fetch_transcript(
    video_id: str,
    languages: tuple[str, ...] = ("en",),
):
    """
    Fetch a YouTube video's transcript.

    Args:
        video_id: YouTube video ID.
        languages: Preferred transcript language codes.

    Returns:
        FetchedTranscript object containing transcript segments.
    """

    logger.info("Fetching transcript for video: %s", video_id)

    try:
        ytt_api = YouTubeTranscriptApi()

        transcript = ytt_api.fetch(
            video_id,
            languages=list(languages),
        )

        logger.info(
            "Transcript fetched via youtube-transcript-api. Language: %s | Segments: %s",
            transcript.language,
            len(transcript),
        )

        return transcript

    except (IpBlocked, RequestBlocked) as block_err:
        logger.warning(
            "youtube-transcript-api blocked (%s) for %s; falling back to yt-dlp.",
            type(block_err).__name__,
            video_id,
        )
        return _fetch_transcript_via_ytdlp(video_id, languages=languages)

    except Exception:
        logger.exception(
            "Failed to fetch transcript for video: %s",
            video_id,
        )
        raise


# function to clean transcript text (normalize the text mainly)
def clean_transcript_text(text: str) -> str:
    """Clean unnecessary whitespace and characters from transcript text."""

    # Remove unwanted control characters
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)

    # Replace multiple whitespace characters with a single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# below represents the basic structure of transcript object
# {
#     "video_id": "dQw4w9WgXcQ",
#     "language": "English",
#     "language_code": "en",
#     "is_generated": true,
#     "snippets": [
#         {
#             "text": "Hello everyone, welcome to this video.",
#             "start": 0.0,
#             "duration": 3.5
#         },
#         {
#             "text": "Today we are going to learn about Python.",
#             "start": 3.5,
#             "duration": 4.2
#         },
#         {
#             "text": "Let's get started.",
#             "start": 7.7,
#             "duration": 2.1
#         }
#     ]
# }


# We import Python's built-in `logging` module because it provides the actual logging functionality (`getLogger`, `info`, `error`, etc.).

# Our `app/core/logging.py` file only **configures logging globally** (format, level, etc.).

# So:
# - `logging` → provides logging functions.
# - `app/core/logging.py` → configures how those functions behave.
