from urllib.parse import urlparse, parse_qs
import re

from yt_dlp import YoutubeDL


def extract_video_id(url: str) -> str:
    """Extract and validate a YouTube video ID."""

    parsed_url = urlparse(url.strip())

    hostname = parsed_url.hostname or ""

    video_id = None

    # Standard YouTube URL
    if hostname in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]

        elif parsed_url.path.startswith(("/shorts/", "/embed/", "/live/")):
            video_id = parsed_url.path.split("/")[2]

    # Shortened YouTube URL
    elif hostname == "youtu.be":
        video_id = parsed_url.path.strip("/").split("/")[0]

    # Validate video ID
    if not video_id or not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL or video ID.")

    return video_id


def fetch_video_title(video_url_or_id: str) -> str:
    """Fetch a YouTube video's title using yt-dlp without downloading it."""

    # Accept either a video ID or a YouTube URL
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_url_or_id.strip()):
        video_id = video_url_or_id.strip()
    else:
        video_id = extract_video_id(video_url_or_id)

    video_url = f"https://www.youtube.com/watch?v={video_id}"

    ydl_options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }

    try:
        with YoutubeDL(ydl_options) as ydl:
            info = ydl.extract_info(video_url, download=False)

            title = info.get("title")

            if not title:
                raise RuntimeError("YouTube video title was not found.")

            return title

    except Exception as error:
        raise RuntimeError(f"Unable to fetch YouTube video title: {error}") from error
