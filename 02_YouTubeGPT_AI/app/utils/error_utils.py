def get_friendly_error_message(exc: Exception) -> str:
    """Map backend exceptions to short, user-friendly messages without secrets or class names."""

    msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()

    if "question cannot be empty" in msg:
        return "Please enter a non-empty question."

    if "invalid youtube url" in msg or "invalid youtube video id" in msg:
        return "That doesn't look like a valid YouTube URL. Please check the link and try again."

    if (
        exc_name in ("ipblocked", "requestblocked")
        or "blocking requests from your ip" in msg
    ):
        return (
            "YouTube is temporarily blocking transcript requests from this network. "
            "Please try again later or switch networks (for example a phone hotspot)."
        )

    if ("transcript" in msg or "subtitles" in msg) and (
        "disabled" in msg or "no transcript" in msg or "could not retrieve" in msg or "no usable segments" in msg
    ):
        return "No usable English transcript was found for this video."

    if "401" in msg or "invalid api key" in msg or "openrouter_api_key" in msg or "authentication" in msg or "unauthorized" in msg:
        return "Authentication failed. Please check your OpenRouter API key in .env."

    if "429" in msg or "rate limit" in msg or "quota" in msg:
        return "OpenRouter rate limit or daily quota reached. Please wait a bit or try again later."

    if (
        isinstance(exc, ConnectionError)
        or "connection error" in msg
        or "getaddrinfo" in msg
        or "network" in msg
        or "timed out" in msg
        or "timeout" in msg
    ):
        return "Network connection error. Please check your internet connection and try again."

    return "Something went wrong while processing your request. Please try again."
