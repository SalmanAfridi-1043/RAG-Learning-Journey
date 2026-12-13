import logging

from app.utils.youtube_utils import extract_video_id, fetch_video_title
from app.schemas.video_schema import VideoMetadata
from app.services.transcript_service import fetch_transcript
from app.services.document_service import (
    create_transcript_documents,
    split_transcript_documents,
)
from app.services.embedding_service import generate_embeddings
from app.vectorstore.chroma_store import (
    add_documents_to_collection,
    get_video_metadata,
    video_exists,
)
from app.services.chat_service import answer_video_question, stream_answer_question
from app.config.settings import TOP_K, MAX_DISTANCE


logger = logging.getLogger(__name__)


def process_video(video_url: str) -> dict:
    """
    Process a YouTube video and store its transcript chunks in ChromaDB.

    Steps:
    URL -> Video ID -> Title -> Transcript -> Documents
    -> Chunks -> Embeddings -> ChromaDB
    """

    try:
        # 1. Extract and validate video ID.
        video_id = extract_video_id(video_url)

        logger.info("Starting video processing: %s", video_id)

        # 2. Check whether this video is already stored.
        if video_exists(video_id):
            logger.info("Video already exists in ChromaDB: %s", video_id)

            stored_meta = get_video_metadata(video_id) or {}
            title = stored_meta.get("title") or f"YouTube Video ({video_id})"

            return {
                "status": "already_processed",
                "video_id": video_id,
                "title": title,
                "chunks_stored": 0,
            }

        # 3. Fetch video title using yt-dlp (with safe fallback).
        try:
            title = fetch_video_title(video_id)
        except Exception:
            logger.warning("Unable to fetch title for %s via yt-dlp; using fallback.", video_id)
            title = f"YouTube Video ({video_id})"

        # 4. Fetch transcript.
        transcript = fetch_transcript(video_id)

        # 5. Create video metadata.
        video = VideoMetadata(
            video_id=video_id,
            video_url=f"https://www.youtube.com/watch?v={video_id}",
            title=title,
            language=transcript.language,
            is_generated=transcript.is_generated,
        )

        # 6. Convert transcript segments into Documents.
        documents = create_transcript_documents(transcript, video)

        if not documents:
            raise ValueError("The video transcript contains no usable segments.")

        # 7. Split Documents into timestamp-aware chunks.
        chunks = split_transcript_documents(documents)

        if not chunks:
            raise ValueError("No transcript chunks were created.")

        logger.info("Created %s transcript chunks.", len(chunks))

        # 8. Generate embeddings.
        vectors = generate_embeddings(chunks)

        # 9. Store chunks and embeddings in ChromaDB.
        stored_count = add_documents_to_collection(chunks, vectors)

        logger.info(
            "Video processing completed: %s | Chunks stored: %s",
            video_id,
            stored_count,
        )

        return {
            "status": "processed",
            "video_id": video_id,
            "title": title,
            "language": video.language,
            "is_generated": video.is_generated,
            "total_segments": len(documents),
            "total_chunks": len(chunks),
            "chunks_stored": stored_count,
        }

    except Exception:
        logger.exception("Video processing failed.")
        raise


def ask_question(
    question: str,
    video_id: str,
    chat_history: list | None = None,
):
    """
    Answer a question using the selected video's transcript.
    """

    try:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not video_id or not video_id.strip():
            raise ValueError("Video ID cannot be empty.")

        return answer_video_question(
            question=question,
            video_id=video_id,
            top_k=TOP_K,
            max_distance=MAX_DISTANCE,
            chat_history=chat_history,
        )

    except Exception:
        logger.exception("Failed to answer the video question.")
        raise


def stream_question(
    question: str,
    video_id: str,
    chat_history: list | None = None,
):
    """Stream an answer for a question using the selected video's transcript."""

    try:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not video_id or not video_id.strip():
            raise ValueError("Video ID cannot be empty.")

        return stream_answer_question(
            question=question,
            video_id=video_id,
            top_k=TOP_K,
            max_distance=MAX_DISTANCE,
            chat_history=chat_history,
        )

    except Exception:
        logger.exception("Failed to stream the video question.")
        raise
