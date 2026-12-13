import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from app.utils.timestamp_utils import (
    format_timestamp,
    generate_timestamp_url,
)


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """
You are YouTubeGPT AI, an intelligent assistant
that answers questions about YouTube videos.

Your task is to answer the user's questions using
ONLY the provided video transcript context.


STRICT RULES:

1. Use only the information provided in the transcript.
2. Never invent facts or use outside knowledge.
3. If the transcript does not contain the answer,
   clearly say that the information is not available
   in this video's transcript.
4. Provide clear, natural, and detailed answers.
5. Keep answers relevant to the user's question.
6. Do not assume information that is not explicitly
   supported by the transcript.
7. When relevant timestamps are provided, include
   clickable timestamp references in your answer.
8. Use the exact YouTube Timestamp Link provided
   with the corresponding transcript chunk.
9. Format timestamp references as Markdown links:
   [Watch at 00:08](EXACT_YOUTUBE_TIMESTAMP_URL)
10. Never invent timestamps, construct new timestamp
    URLs, or modify the provided URLs.
11. If the transcript context is empty, unavailable,
    or contains no relevant information, do not answer
    using your general knowledge.
12. If the context does not support the answer,
    clearly explain that the information could not
    be found in the video's transcript.
13. Never treat an unrelated transcript passage
    as evidence for answering the question.

ACTIVE VIDEO:
{video_title}

VIDEO ID:
{video_id}

TRANSCRIPT CONTEXT:
{context}
"""


QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a question rewriting assistant.

            Your task is to rewrite the user's latest question
            into a standalone question using the conversation
            history.

            Rules:
            1. Resolve ALL pronouns and vague references ("it", "she", "he", "they", "that", "this") using both the previous question and answer in conversation history.
            2. Replace conversational filler (e.g. "did she say", "did he mention") with a direct, search-friendly standalone question about the exact subject.
            3. Preserve the original meaning.
            4. Do not answer the question.
            5. Do not add unrelated information.
            6. If the question is already standalone, keep it unchanged.
            7. Return ONLY the rewritten question.
            """,
        ),
        MessagesPlaceholder(
            variable_name="chat_history",
            optional=True,
        ),
        ("human", "{question}"),
    ]
)


rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(
            variable_name="chat_history",
            optional=True,
        ),
        ("human", "{question}"),
    ]
)


logger.info("RAG prompt template initialized successfully.")


def format_transcript_context(results: list[dict]) -> str:
    """
    Format retrieved transcript chunks into RAG context
    with accurate YouTube timestamp references.
    """

    if not results:
        logger.warning("No transcript chunks available for context.")
        return ""

    context_parts = []

    for result in results:
        start = result.get("start")
        end = result.get("end")

        video_id = result.get("video_id", "Unknown")

        # Generate timestamp information
        timestamp = format_timestamp(start)
        end_timestamp = format_timestamp(end)

        timestamp_url = generate_timestamp_url(
            video_id=video_id,
            seconds=start,
        )

        chunk_context = f"""
            Video Title: {result.get("title", "Unknown")}
            Video ID: {video_id}

            Timestamp: {timestamp} - {end_timestamp}

            YouTube Timestamp Link: {timestamp_url}

            Transcript:
            {result["text"]}
        """

        context_parts.append(chunk_context.strip())

    context = "\n\n".join(context_parts)

    logger.info("Formatted %s transcript chunks.", len(results))

    return context
