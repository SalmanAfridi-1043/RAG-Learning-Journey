import logging
from langchain_core.documents import Document
from app.core.embeddings import embeddings


logger = logging.getLogger(__name__)


def generate_embeddings(documents: list[Document]) -> list[list[float]]:
    """
    Generate embeddings for transcript documents.

    Args:
        documents: List of transcript chunks.

    Returns:
        A list of numerical embedding vectors.
    """

    if not documents:
        logger.warning("No documents provided for embedding generation.")
        return []

    try:
        texts = [document.page_content for document in documents]

        vectors = embeddings.embed_documents(texts)

        logger.info("Successfully generated embeddings for %s documents.", len(vectors))

        return vectors

    except Exception:
        logger.exception("Failed to generate document embeddings.")
        raise
