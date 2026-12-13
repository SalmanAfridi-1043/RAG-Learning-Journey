import logging

from app.services.retrieval_service import retrieve_chunks
from app.vectorstore.chroma_store import get_spread_video_chunks
from app.prompts.rag_prompts import format_transcript_context
from app.config.settings import TOP_K, MAX_DISTANCE, BROAD_QUESTION_KEYWORDS
from app.core.llm import model
from app.prompts.rag_prompts import rag_prompt
from app.prompts.rag_prompts import QUERY_REWRITE_PROMPT
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
)


logger = logging.getLogger(__name__)


def generate_answer(
    question: str,
    context: str,
    video_title: str,
    video_id: str,
    chat_history: list[BaseMessage] | None = None,
) -> str:
    """
    Generate an answer using the provided transcript context.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        prompt_value = rag_prompt.invoke(
            {
                "question": question,
                "context": context,
                "video_title": video_title,
                "video_id": video_id,
                "chat_history": chat_history or [],
            }
        )

        response = model.invoke(prompt_value)

        answer = response.content

        if not isinstance(answer, str):
            raise ValueError("LLM returned an unexpected response format.")

        logger.info("Answer generated successfully.")

        return answer

    except Exception:
        logger.exception("Failed to generate answer.")
        raise


def rewrite_followup_question(
    question: str,
    chat_history: list[BaseMessage] | None = None,
) -> str:
    """
    Convert a follow-up question into a standalone question.
    """

    if not chat_history:
        return question

    try:
        prompt_value = QUERY_REWRITE_PROMPT.invoke(
            {
                "question": question,
                "chat_history": chat_history,
            }
        )

        response = model.invoke(prompt_value)

        rewritten_question = response.content.strip()

        logger.info("Follow-up question rewritten successfully.")

        return rewritten_question

    except Exception:
        logger.exception("Question rewriting failed.")
        raise


def update_chat_history(
    question: str,
    answer: str,
    chat_history: list[BaseMessage] | None = None,
    max_turns: int = 5,
) -> list[BaseMessage]:
    """
    Add the latest user question and AI answer
    while keeping only the latest conversation turns.
    """

    if max_turns < 1:
        raise ValueError("max_turns must be at least 1.")

    updated_history = list(chat_history or [])

    updated_history.extend(
        [
            HumanMessage(content=question),
            AIMessage(content=answer),
        ]
    )

    # Keep only the latest complete conversation turns.
    max_messages = max_turns * 2
    updated_history = updated_history[-max_messages:]

    logger.info(
        "Conversation history updated. Retained %s turns.",
        len(updated_history) // 2,
    )

    return updated_history


# Retained for stateless/UI callers (e.g., Streamlit); cli.py manages active_video_id inline.
def manage_video_context(
    current_video_id: str,
    active_video_id: str | None = None,
    chat_history: list[BaseMessage] | None = None,
) -> tuple[str, list[BaseMessage]]:
    """
    Maintain conversation history for the active video.

    Reset history when the user switches to another video.
    """

    if active_video_id != current_video_id:
        logger.info("Video changed. Resetting conversation history.")

        return current_video_id, []

    return current_video_id, list(chat_history or [])


def is_broad_question(query: str) -> bool:
    """Return True if the query is a broad/summary question."""

    q_lower = query.lower()
    return any(kw in q_lower for kw in BROAD_QUESTION_KEYWORDS)


NO_RESULTS_FALLBACK = (
    "I couldn't find relevant information about this question in the video's transcript."
)


def _prepare_rag_prompt(
    question: str,
    video_id: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    chat_history: list[BaseMessage] | None = None,
):
    """Shared retrieval + prompt preparation for both invoke and stream paths."""

    retrieval_query = rewrite_followup_question(
        question=question,
        chat_history=chat_history,
    )

    if is_broad_question(retrieval_query):
        logger.info("Broad question detected; using spread chunks for video %s.", video_id)
        results = get_spread_video_chunks(video_id=video_id, max_chunks=8)
    else:
        results = retrieve_chunks(
            query=retrieval_query,
            top_k=top_k,
            max_distance=max_distance,
            video_id=video_id,
        )

    if not results:
        logger.info("No relevant transcript chunks found.")
        return None, NO_RESULTS_FALLBACK

    context = format_transcript_context(results)
    video_title = results[0].get("title", "Unknown Video")

    prompt_value = rag_prompt.invoke(
        {
            "question": question,
            "context": context,
            "video_title": video_title,
            "video_id": video_id,
            "chat_history": chat_history or [],
        }
    )
    return prompt_value, None


def answer_video_question(
    question: str,
    video_id: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    chat_history: list[BaseMessage] | None = None,
) -> str:
    """
    Retrieve relevant transcript chunks and generate an answer.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        prompt_value, fallback = _prepare_rag_prompt(
            question=question,
            video_id=video_id,
            top_k=top_k,
            max_distance=max_distance,
            chat_history=chat_history,
        )
        if prompt_value is None:
            return fallback

        response = model.invoke(prompt_value)
        answer = response.content
        if not isinstance(answer, str):
            raise ValueError("LLM returned an unexpected response format.")

        logger.info("Answer generated successfully.")
        return answer

    except Exception:
        logger.exception("Failed to answer video question.")
        raise


def stream_answer_question(
    question: str,
    video_id: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    chat_history: list[BaseMessage] | None = None,
):
    """Stream an answer for a video question, yielding text chunks."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        prompt_value, fallback = _prepare_rag_prompt(
            question=question,
            video_id=video_id,
            top_k=top_k,
            max_distance=max_distance,
            chat_history=chat_history,
        )
        if prompt_value is None:
            yield fallback
            return

        for chunk in model.stream(prompt_value):
            content = getattr(chunk, "content", None)
            if isinstance(content, str) and content:
                yield content

        logger.info("Streamed answer generated successfully.")

    except Exception:
        logger.exception("Failed to stream video question answer.")
        raise
