from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.core.embeddings import embeddings


# 1. Sample Knowledge Base
documents = [
    Document(
        page_content=(
            "Machine learning models learn patterns from data "
            "and make predictions using training algorithms."
        ),
        metadata={"doc_id": "ml_1", "category": "machine_learning"},
    ),
    Document(
        page_content=(
            "Supervised learning uses labeled training data "
            "to train models for classification and regression."
        ),
        metadata={"doc_id": "ml_2", "category": "machine_learning"},
    ),
    Document(
        page_content=(
            "Unsupervised learning discovers hidden patterns "
            "and clusters in unlabeled datasets."
        ),
        metadata={"doc_id": "ml_3", "category": "machine_learning"},
    ),
    Document(
        page_content=(
            "Deep learning uses multi-layer neural networks "
            "to learn complex representations from data."
        ),
        metadata={"doc_id": "dl_1", "category": "deep_learning"},
    ),
    Document(
        page_content=(
            "Convolutional neural networks are commonly used "
            "for image recognition and computer vision."
        ),
        metadata={"doc_id": "dl_2", "category": "deep_learning"},
    ),
    Document(
        page_content=(
            "Retrieval Augmented Generation retrieves external "
            "information before generating an LLM response."
        ),
        metadata={"doc_id": "rag_1", "category": "rag"},
    ),
    Document(
        page_content=(
            "Vector databases store embeddings and support semantic similarity search."
        ),
        metadata={"doc_id": "rag_2", "category": "rag"},
    ),
]


# 2. Create Vector Store
def create_vector_store():

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="retrieval_optimization_demo",
    )

    return vector_store


# 3. Display Retrieved Documents
def display_results(
    title: str,
    retrieved_docs: list[Document],
) -> None:

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for index, doc in enumerate(retrieved_docs, start=1):
        print(f"\nDocument {index}")
        print(f"ID: {doc.metadata['doc_id']}")
        print(f"Category: {doc.metadata['category']}")
        print(f"Content: {doc.page_content}")


# 4. Similarity Search
def similarity_search(vector_store, query: str):

    results = vector_store.similarity_search(
        query=query,
        k=3,
    )

    display_results(
        "SIMILARITY SEARCH",
        results,
    )


# 5. Maximum Marginal Relevance Search
def mmr_search(vector_store, query: str):

    results = vector_store.max_marginal_relevance_search(
        query=query,
        k=3,
        fetch_k=6,
        lambda_mult=0.5,
    )

    display_results(
        "MMR SEARCH",
        results,
    )


# 6. Metadata Filtering
def metadata_filtered_search(
    vector_store,
    query: str,
):

    results = vector_store.similarity_search(
        query=query,
        k=3,
        filter={"category": "deep_learning"},
    )

    display_results(
        "METADATA FILTERED SEARCH",
        results,
    )


# 7. Main Execution
if __name__ == "__main__":
    vector_store = create_vector_store()

    query = "How do neural networks learn patterns from data?"

    print(f"\nUser Query: {query}")

    # Technique 1
    similarity_search(
        vector_store,
        query,
    )

    # Technique 2
    mmr_search(
        vector_store,
        query,
    )

    # Technique 3
    metadata_filtered_search(
        vector_store,
        query,
    )


# 1. Similarity Search
# - Finds documents semantically similar to the query.
# - k=3 retrieves the three most similar documents.


# 2. MMR (Maximum Marginal Relevance)
#   MMR tries to balance two things:
#       - Relevance to the user's query.
#       - Diversity among retrieved documents.

# Parameter	            Meaning
# k=3	                Final documents to return
# fetch_k=6	            Initial candidate documents
# lambda_mult=0.5	    Balance between relevance and diversity
