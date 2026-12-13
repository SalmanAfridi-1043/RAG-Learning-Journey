def format_timestamp(seconds: float) -> str:
    """
    Convert seconds into a readable timestamp.

    Examples:
        8    -> 00:08
        65   -> 01:05
        3665 -> 01:01:05
    """

    if seconds < 0:
        raise ValueError("Timestamp cannot be negative.")

    total_seconds = int(seconds)

    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def generate_timestamp_url(video_id: str, seconds: float) -> str:
    """
    Generate a YouTube URL that starts at a specific timestamp.
    """

    # youtube video id has 11 characters
    if not video_id or len(video_id) != 11:
        raise ValueError("Invalid YouTube video ID.")

    if seconds < 0:
        raise ValueError("Timestamp cannot be negative.")

    total_seconds = int(seconds)

    return f"https://www.youtube.com/watch?v={video_id}&t={total_seconds}s"


def create_timestamp_link(video_id: str, seconds: float) -> dict:
    """
    Create a readable timestamp and its YouTube URL.
    """

    return {
        "timestamp": format_timestamp(seconds),
        "url": generate_timestamp_url(video_id, seconds),
    }

    # Why return a dictionary:
    # Because later, our chatbot can access both values independently:
