import logging

from app.vectorstore.chroma_store import get_or_create_collection
from app.core.embeddings import embeddings
from app.config.settings import TOP_K, MAX_DISTANCE

logger = logging.getLogger(__name__)


def retrieve_chunks(
    query: str,
    top_k: int = TOP_K,
    max_distance: float = MAX_DISTANCE,
    video_id: str | None = None,
) -> list[dict]:
    """Retrieve relevant transcript chunks with timestamp information."""

    try:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if max_distance < 0:
            raise ValueError("max_distance cannot be negative.")

        collection = get_or_create_collection()

        query_vector = embeddings.embed_query(query)

        query_options = {
            "query_embeddings": [query_vector],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }

        if video_id:
            query_options["where"] = {"video_id": video_id}

        results = collection.query(**query_options)

        retrieved_chunks = []

        if not results["ids"] or not results["ids"][0]:
            logger.info("No matching chunks found.")
            return []

        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]

            if distance > max_distance:
                continue

            metadata = results["metadatas"][0][i]

            retrieved_chunks.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "video_id": metadata.get("video_id"),
                    "video_url": metadata.get("video_url"),
                    "title": metadata.get("title"),
                    "start": metadata.get("start"),
                    "end": metadata.get("end"),
                    "duration": metadata.get("duration"),
                    "metadata": metadata,
                    "distance": distance,
                }
            )

        logger.info("Retrieved %s relevant chunks.", len(retrieved_chunks))

        return retrieved_chunks

    except Exception:
        logger.exception("Failed to retrieve transcript chunks.")
        raise
