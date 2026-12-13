from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from app.services.transcript_service import clean_transcript_text
from app.schemas.transcript_schema import TranscriptSegment
from app.schemas.video_schema import VideoMetadata


def create_transcript_documents(transcript, video: VideoMetadata) -> list[Document]:
    """Convert YouTube transcript segments into LangChain Documents."""

    documents = []

    for index, segment in enumerate(transcript):
        # Validate each transcript segment using pydantic's TranscriptSegment model
        validated_segment = TranscriptSegment(
            text=clean_transcript_text(segment.text),
            start=segment.start,
            duration=segment.duration,
        )

        # Prepare document metadata
        metadata = {
            "video_id": video.video_id,
            "video_url": video.video_url,
            "language": video.language,
            "is_generated": video.is_generated,
            "start": validated_segment.start,
            "duration": validated_segment.duration,
            "end": validated_segment.start + validated_segment.duration,
            "segment_index": index,
        }

        # Add title only when available
        if video.title:
            metadata["title"] = video.title

        # Create LangChain Document
        document = Document(page_content=validated_segment.text, metadata=metadata)

        documents.append(document)

    return documents


def split_transcript_documents(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Split transcript documents while preserving timestamp metadata."""

    if not documents:
        return []

    # Combine all transcript segments into one text
    full_text = ""
    segment_positions = []

    for document in documents:
        if full_text:
            full_text += " "

        segment_start = len(full_text)
        full_text += document.page_content
        segment_end = len(full_text)

        segment_positions.append(
            {
                "char_start": segment_start,
                "char_end": segment_end,
                "start": document.metadata["start"],
                "end": document.metadata["end"],
                "segment_index": document.metadata["segment_index"],
            }
        )

    # Split the combined transcript
    source_metadata = documents[0].metadata

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(
        [Document(page_content=full_text, metadata=source_metadata.copy())]
    )

    # Restore timestamp information for every chunk
    for chunk_index, chunk in enumerate(chunks):
        chunk_start = chunk.metadata["start_index"]
        chunk_end = chunk_start + len(chunk.page_content)

        matching_segments = [
            segment
            for segment in segment_positions
            if (segment["char_start"] < chunk_end and segment["char_end"] > chunk_start)
        ]

        if matching_segments:
            first_segment = matching_segments[0]
            last_segment = matching_segments[-1]

            chunk.metadata.update(
                {
                    "start": first_segment["start"],
                    "end": last_segment["end"],
                    "duration": last_segment["end"] - first_segment["start"],
                    "segment_indices": [
                        segment["segment_index"] for segment in matching_segments
                    ],
                    "chunk_index": chunk_index,
                }
            )

    return chunks


# The `create_transcript_documents` function takes a YouTube transcript and video metadata as input, validates each transcript segment, cleans the text, and converts them into LangChain Document objects with associated metadata.

# The `split_transcript_documents` function takes a list of LangChain Document objects, combines their text, and splits it into smaller chunks while preserving the original timestamp metadata for each chunk.
