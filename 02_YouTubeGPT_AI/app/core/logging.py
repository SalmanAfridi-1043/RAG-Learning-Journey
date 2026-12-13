import logging


def setup_logging() -> None:
    """Configure application-wide logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# Initialize logging
setup_logging()


# Logging allows our application to record important events, warnings, and errors while running.

# For example:
# - Transcript extraction started.
# - Video successfully processed.
# - Embeddings generated.
# - Database connection failed.
# - An unexpected error occurred.

# Instead of relying entirely on print(), we'll use Python's built-in logging module.
