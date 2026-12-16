import re
import numpy as np

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.embeddings import embeddings


# 1. Sample Document
document = """
Machine Learning is a branch of Artificial Intelligence.
It enables computers to learn patterns from data.
Machine learning models can make predictions without
being explicitly programmed for every task.

Deep Learning is a subset of Machine Learning.
It uses neural networks with multiple layers.
Deep learning is commonly used in image recognition
and natural language processing.

Retrieval Augmented Generation is a technique used
in modern AI applications.
It combines information retrieval with language generation.
RAG allows LLMs to retrieve external knowledge before
generating answers.

ChromaDB is a vector database.
It stores embeddings and supports similarity search.
It is commonly used in Retrieval Augmented Generation
applications.
"""


# TYPE 1 CHUNKING TECHNIQUE --------------------------------------------


# 2. Fixed-Size Chunking
def fixed_size_chunking(
    text: str,
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[str]:

    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# TYPE 2 CHUNKING TECHNIQUE -------------------------------------------


# 3. Recursive Chunking
def recursive_chunking(
    text: str,
    chunk_size: int = 250,
    overlap: int = 40,
) -> list[str]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        # It attempts to preserve paragraphs and sentences before splitting smaller sections.
    )

    return splitter.split_text(text)


# TYPE 3 CHUNKING TECHNIQUE --------------------------------------


# 4. Split Document into Sentences
def split_into_sentences(text: str) -> list[str]:

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip(),
    )

    return [sentence.strip() for sentence in sentences if sentence.strip()]


# 5. Calculate Cosine Similarity
def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:

    a = np.array(vector_a)
    b = np.array(vector_b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# 6. Semantic Chunking
def semantic_chunking(
    text: str,
    similarity_threshold: float = 0.65,
) -> list[str]:

    sentences = split_into_sentences(text)

    if not sentences:
        return []

    if len(sentences) == 1:
        return sentences

    # Generate embeddings for all sentences
    sentence_embeddings = embeddings.embed_documents(sentences)

    chunks = []
    current_chunk = [sentences[0]]

    for index in range(1, len(sentences)):
        similarity = cosine_similarity(
            sentence_embeddings[index - 1],
            sentence_embeddings[index],
        )

        if similarity >= similarity_threshold:
            current_chunk.append(sentences[index])

        else:
            chunks.append(" ".join(current_chunk))

            current_chunk = [sentences[index]]

    # Add remaining sentences
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# Display of all the Three types of Chunking ---------------------------


# 7. Display Chunking Results
def display_chunks(
    strategy_name: str,
    chunks: list[str],
) -> None:

    print("\n" + "=" * 60)
    print(strategy_name)
    print("=" * 60)

    print(f"Total Chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print("-" * 40)
        print(chunk)
        print(f"Characters: {len(chunk)}")


# 8. Main Execution
if __name__ == "__main__":
    print("CHUNKING COMPARISON EXPERIMENT")

    # Fixed-Size
    fixed_chunks = fixed_size_chunking(document)

    display_chunks(
        "FIXED-SIZE CHUNKING",
        fixed_chunks,
    )

    # Recursive
    recursive_chunks = recursive_chunking(document)

    display_chunks(
        "RECURSIVE CHUNKING",
        recursive_chunks,
    )

    # Semantic
    semantic_chunks = semantic_chunking(
        document,
        similarity_threshold=0.65,
    )

    display_chunks(
        "SEMANTIC CHUNKING",
        semantic_chunks,
    )

    # Final Comparison
    print("\n" + "=" * 60)
    print("FINAL CHUNKING COMPARISON")
    print("=" * 60)

    print(f"Fixed-size Chunks: {len(fixed_chunks)}")
    print(f"Recursive Chunks:  {len(recursive_chunks)}")
    print(f"Semantic Chunks:   {len(semantic_chunks)}")


# 1. Fixed-size chunking:
# Divides text into equal-sized character sections with overlapping content.


# 2. Recursive chunking:
# Tries different separators in order
# It attempts to preserve paragraphs and sentences before splitting smaller sections.


# 3. Semantic chunking:
# - Splits the document into sentences.
# - Generates an embedding for each sentence.
# - Calculates cosine similarity between consecutive sentences.
# - Groups similar sentences together.
# - Starts a new chunk when similarity falls below the threshold.


# Important Takeaway:
# Strategy	        Main advantage
# Fixed-size	    Simple and predictable
# Recursive	        Better preservation of text structure
# Semantic	        Groups information based on meaning


# In real RAG applications, chunk size, overlap, and semantic boundaries can significantly affect retrieval quality.
