from langchain_core.documents import Document
from langchain_chroma import Chroma

from app.core.embeddings import embeddings


# 1. Sample Knowledge Base
documents = [
    Document(
        page_content=(
            "Machine learning enables computers to learn "
            "patterns from data and make predictions."
        ),
        metadata={"doc_id": "ml_basics"},
    ),
    Document(
        page_content=(
            "Machine learning helps automate tasks, "
            "improve predictions, and discover patterns."
        ),
        metadata={"doc_id": "ml_benefits"},
    ),
    Document(
        page_content=(
            "Deep learning uses neural networks with "
            "multiple layers to learn complex patterns."
        ),
        metadata={"doc_id": "deep_learning"},
    ),
    Document(
        page_content=(
            "Databases organize, store, and manage "
            "structured and unstructured information."
        ),
        metadata={"doc_id": "databases"},
    ),
    Document(
        page_content=(
            "Python is a programming language commonly "
            "used in AI, automation, and data science."
        ),
        metadata={"doc_id": "python"},
    ),
    Document(
        page_content=(
            "Supervised learning trains models using labeled data to make predictions."
        ),
        metadata={"doc_id": "supervised_learning"},
    ),
]


# 2. Evaluation Queries
evaluation_data = [
    {
        "query": "What are the benefits of machine learning?",
        "relevant_ids": ["ml_benefits", "ml_basics"],
    },
    {
        "query": "How does deep learning work?",
        "relevant_ids": ["deep_learning"],
    },
    {
        "query": "What is supervised learning?",
        "relevant_ids": ["supervised_learning"],
    },
]


# 3. Calculate Retrieval Metrics
def calculate_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> dict:

    # collect all the retrieved id's if it exists in relevent id's
    # if retrieved id's are relevent then collect/store it.
    relevant_retrieved = [doc_id for doc_id in retrieved_ids if doc_id in relevant_ids]

    precision = len(relevant_retrieved) / k

    recall = len(relevant_retrieved) / len(relevant_ids)

    reciprocal_rank = 0.0

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


# 4. Main Evaluation
def evaluate_retrieval(top_k: int = 3) -> None:

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="retrieval_quality_demo",
    )

    total_precision = 0
    total_recall = 0
    total_mrr = 0

    for item in evaluation_data:
        query = item["query"]
        relevant_ids = item["relevant_ids"]

        retrieved_docs = vector_store.similarity_search(
            query=query,
            k=top_k,
        )

        retrieved_ids = [doc.metadata["doc_id"] for doc in retrieved_docs]

        metrics = calculate_metrics(
            retrieved_ids=retrieved_ids,
            relevant_ids=relevant_ids,
            k=top_k,
        )

        total_precision += metrics["precision"]
        total_recall += metrics["recall"]
        total_mrr += metrics["mrr"]

        print("\n" + "=" * 55)
        print(f"Query: {query}")

        print("\nRetrieved Documents:")
        for rank, doc in enumerate(retrieved_docs, start=1):
            print(f"{rank}. {doc.metadata['doc_id']}")

        print("\nMetrics:")
        print(f"Precision@{top_k}: {metrics['precision']:.2f}")
        print(f"Recall@{top_k}:    {metrics['recall']:.2f}")
        print(f"MRR:              {metrics['mrr']:.2f}")

    # Average Evaluation Results
    total_queries = len(evaluation_data)

    print("\n" + "=" * 55)
    print("OVERALL RETRIEVAL QUALITY")
    print("=" * 55)

    print(f"Average Precision@{top_k}: {total_precision / total_queries:.2f}")
    print(f"Average Recall@{top_k}:    {total_recall / total_queries:.2f}")
    print(f"Mean Reciprocal Rank:      {total_mrr / total_queries:.2f}")


if __name__ == "__main__":
    evaluate_retrieval(top_k=3)


# Retrieval Quality measures how effectively our RAG system retrieves the correct and relevant documents for a given user query.

# In simple words: Are we retrieving the right information from our knowledge base?


# We use these three metrics because retrieving documents isn't enough. We need to know whether we're retrieving the right documents.

# Each metric tells us :

# 1. Precision@K — Are retrieved documents relevant?
#   Higher precision = less irrelevant information.

# 2. Recall@K — Are we finding all relevant documents?
#   It measures how many relevant documents we successfully retrieved out of all relevant documents available.
#   Higher recall = fewer relevant documents missed.


# 3. MRR — How early do we find the first relevant document?
# MRR stands for Mean Reciprocal Rank.


# Why do we need all three?

# Metric	    Main purpose
# Precision	    Avoid irrelevant documents
# Recall	    Avoid missing relevant documents
# MRR	        Put relevant documents higher


# Precision - Are they relevant?
# Recall - Did we miss any?
# MRR - Are they ranked well?


# Real-world benefit: These metrics help us diagnose retrieval problems instead of randomly changing chunk sizes, embeddings, or top_k.
