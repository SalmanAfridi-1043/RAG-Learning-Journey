import logging
import json
import chromadb

from app.config.settings import CHROMA_DIR


logger = logging.getLogger(__name__)


def get_chroma_client() -> chromadb.PersistentClient:
    """
    Initialize and return a persistent ChromaDB client.
    """

    try:
        # - mkdir(): Creates the storage directory if it doesn't exist.
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        logger.info("ChromaDB initialized at: %s", CHROMA_DIR)

        return client

    except Exception:
        logger.exception("Failed to initialize ChromaDB.")
        raise


def get_or_create_collection(collection_name: str = "youtube_transcripts"):
    """
    Get an existing ChromaDB collection or create a new one.
    """

    try:
        client = get_chroma_client()

        collection = client.get_or_create_collection(
            name=collection_name, metadata={"description": "YouTube transcript chunks"}
        )

        logger.info("Collection '%s' is ready.", collection_name)

        return collection

    except Exception:
        logger.exception("Failed to get or create collection '%s'.", collection_name)
        raise


def add_documents_to_collection(documents: list, vectors: list[list[float]]) -> int:
    """
    Store transcript chunks, embeddings, and metadata in ChromaDB.
    """

    if not documents:
        logger.warning("No documents provided for storage.")
        return 0

    if len(documents) != len(vectors):
        raise ValueError("Number of documents must match number of embedding vectors.")

    try:
        collection = get_or_create_collection()

        ids = []
        texts = []
        metadatas = []

        for document in documents:
            metadata = document.metadata

            video_id = metadata.get("video_id")
            chunk_index = metadata.get("chunk_index")

            if not video_id or chunk_index is None:
                raise ValueError("Each document must contain video_id and chunk_index.")

            chunk_id = f"{video_id}_{chunk_index}"

            # ChromaDB metadata must not contain None values coz chromaDB does not support None values in metadata. We will clean the metadata before storing it.
            clean_metadata = {}

            for key, value in metadata.items():
                if value is None:
                    continue

                if isinstance(value, (list, dict)):
                    value = json.dumps(value)

                clean_metadata[key] = value

            ids.append(chunk_id)
            texts.append(document.page_content)
            metadatas.append(clean_metadata)

        collection.upsert(
            ids=ids, documents=texts, embeddings=vectors, metadatas=metadatas
        )

        logger.info("Successfully stored %s transcript chunks.", len(documents))

        return len(documents)

    except Exception:
        logger.exception("Failed to store transcript chunks.")
        raise


def get_collection_info() -> dict:
    """
    Retrieve basic information about the YouTube transcript collection.
    """

    try:
        collection = get_or_create_collection()

        total_chunks = collection.count()

        records = collection.get(include=["metadatas"])

        video_ids = sorted(
            {
                metadata["video_id"]
                for metadata in records["metadatas"]
                if metadata and metadata.get("video_id")
            }
        )

        info = {
            "collection_name": collection.name,
            "total_chunks": total_chunks,
            "total_videos": len(video_ids),
            "video_ids": video_ids,
        }

        logger.info("Retrieved collection information.")

        return info

    except Exception:
        logger.exception("Failed to retrieve collection information.")
        raise


# below function is used to delete all stored transcript chunks belonging to a video. It returns the number of deleted chunks. so that reprocess or update the video transcript chunks. This is useful when a video transcript is updated or reprocessed, and we want to remove the old chunks before storing the new ones.
def delete_video_chunks(video_id: str) -> int:
    """
    Delete all stored transcript chunks belonging to a video.
    Returns the number of deleted chunks.
    """
    try:
        if not video_id or not video_id.strip():
            raise ValueError("Video ID cannot be empty.")

        collection = get_or_create_collection()

        # Find chunks belonging to this video
        results = collection.get(where={"video_id": video_id}, include=["metadatas"])

        # chunkds ids of the video to be deleted
        ids = results["ids"]

        if not ids:
            logger.info("No chunks found for video: %s", video_id)
            return 0

        # Delete only the matching chunks
        collection.delete(ids=ids)

        deleted_count = len(ids)

        logger.info("Deleted %s chunks for video: %s", deleted_count, video_id)

        return deleted_count

    except Exception:
        logger.exception("Failed to delete video chunks.")
        raise


# checks whether a video's transcript chunks already exist in ChromaDB. This is useful to avoid reprocessing videos that have already been processed and stored.
def video_exists(video_id: str) -> bool:
    """
    Check whether a video's transcript chunks already exist in ChromaDB.
    """

    if not video_id or not video_id.strip():
        raise ValueError("Video ID cannot be empty.")

    try:
        collection = get_or_create_collection()

        results = collection.get(
            where={"video_id": video_id},
            limit=1,
            include=["metadatas"],
        )

        exists = len(results["ids"]) > 0

        logger.info(
            "Video %s already processed: %s",
            video_id,
            exists,
        )

        return exists

    except Exception:
        logger.exception(
            "Failed to check stored chunks for video: %s",
            video_id,
        )
        raise


def get_video_metadata(video_id: str) -> dict | None:
    """Return stored metadata for a processed video, or None if not found."""

    if not video_id or not video_id.strip():
        raise ValueError("Video ID cannot be empty.")

    collection = get_or_create_collection()
    results = collection.get(
        where={"video_id": video_id},
        limit=1,
        include=["metadatas"],
    )
    if not results["metadatas"]:
        return None
    return results["metadatas"][0]


def list_processed_videos() -> list[dict]:
    """Return unique video_id, title, and chunk_count from stored metadata."""

    collection = get_or_create_collection()
    records = collection.get(include=["metadatas"])
    videos: dict[str, dict] = {}

    for meta in records.get("metadatas") or []:
        if not meta or not meta.get("video_id"):
            continue
        vid = meta["video_id"]
        if vid not in videos:
            videos[vid] = {
                "video_id": vid,
                "title": meta.get("title") or f"YouTube Video ({vid})",
                "chunk_count": 0,
            }
        videos[vid]["chunk_count"] += 1

    return sorted(videos.values(), key=lambda v: v["video_id"])


def get_spread_video_chunks(video_id: str, max_chunks: int = 8) -> list[dict]:
    """Return up to max_chunks evenly spaced chunks for a video in timestamp order."""

    if not video_id or not video_id.strip():
        raise ValueError("Video ID cannot be empty.")

    collection = get_or_create_collection()
    results = collection.get(
        where={"video_id": video_id},
        include=["documents", "metadatas"],
    )

    ids = results.get("ids") or []
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []

    if not ids:
        return []

    items = []
    for cid, text, meta in zip(ids, docs, metas):
        meta = meta or {}
        items.append(
            {
                "id": cid,
                "text": text,
                "video_id": meta.get("video_id"),
                "video_url": meta.get("video_url"),
                "title": meta.get("title"),
                "start": meta.get("start", 0.0),
                "end": meta.get("end", 0.0),
                "duration": meta.get("duration"),
                "metadata": meta,
            }
        )

    items.sort(key=lambda x: (x["start"] or 0.0, x["metadata"].get("chunk_index", 0)))

    if len(items) <= max_chunks:
        return items

    step = len(items) / max_chunks
    return [items[int(i * step)] for i in range(max_chunks)]
