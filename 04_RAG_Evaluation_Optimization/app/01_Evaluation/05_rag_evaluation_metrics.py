import re

from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import model


# 1. Evaluation Data
question = "What are the benefits of RAG?"

context = """
RAG reduces hallucinations by providing relevant
external information to language models.

RAG allows LLMs to access updated external knowledge.
"""

answer = """
RAG reduces hallucinations by providing external
information to LLMs. It also allows models to access
updated knowledge and improves answer accuracy.
"""

retrieved_ids = [
    "rag_benefits",
    "rag_knowledge",
    "python_basics",
]

relevant_ids = [
    "rag_benefits",
    "rag_knowledge",
]

TOP_K = 3


# 2. Retrieval Metrics
def calculate_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> dict:

    relevant_retrieved = [
        doc_id for doc_id in retrieved_ids[:k] if doc_id in relevant_ids
    ]

    precision = len(relevant_retrieved) / k

    recall = len(set(relevant_retrieved)) / len(set(relevant_ids))

    reciprocal_rank = 0.0

    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
    }


# 3. LLM Evaluation Prompt
evaluation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        You are an expert RAG evaluation judge.

        Evaluate the given RAG output using the
        specified evaluation metric.

        Metric: {metric}

        Evaluate only the requested metric.

        Scoring:
        5 = Excellent
        4 = Good
        3 = Average
        2 = Poor
        1 = Very poor
        0 = Completely failed

        Return exactly:

        Score: [0-5]
        Reason: [Short explanation]
        """,
        ),
        (
            "human",
            """
        Question:
        {question}

        Retrieved Context:
        {context}

        Generated Answer:
        {answer}
        """,
        ),
    ]
)


# 4. LLM Metric Evaluator
def evaluate_llm_metric(
    metric: str,
    question: str,
    context: str,
    answer: str,
) -> dict:

    chain = evaluation_prompt | model

    result = chain.invoke(
        {
            "metric": metric,
            "question": question,
            "context": context,
            "answer": answer,
        }
    )

    evaluation = result.content

    match = re.search(
        r"Score:\s*([0-5](?:\.\d+)?)",
        evaluation,
        re.IGNORECASE,
    )

    if not match:
        raise ValueError(f"Could not extract {metric} score: {evaluation}")

    score = float(match.group(1))

    return {
        "score": score,
        "evaluation": evaluation,
    }


# 5. Complete Evaluation
def run_evaluation():

    print("\n" + "=" * 55)
    print("RAG EVALUATION REPORT")
    print("=" * 55)

    # Retrieval Evaluation
    retrieval_metrics = calculate_retrieval_metrics(
        retrieved_ids=retrieved_ids,
        relevant_ids=relevant_ids,
        k=TOP_K,
    )

    print("\n--- Retrieval Metrics ---")

    for metric, score in retrieval_metrics.items():
        print(f"{metric.upper()}: {score:.2f}")

    # LLM Evaluation
    llm_metrics = [
        "Answer Relevance",
        "Faithfulness",
        "Context Relevance",
    ]

    llm_scores = {}

    for metric in llm_metrics:
        print("\n" + "-" * 55)
        print(f"Evaluating: {metric}")

        result = evaluate_llm_metric(
            metric=metric,
            question=question,
            context=context,
            answer=answer,
        )

        llm_scores[metric] = result["score"]

        print(result["evaluation"])

    # Final Summary
    print("\n" + "=" * 55)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 55)

    for metric, score in llm_scores.items():
        print(f"{metric}: {score:.2f}/5")

    print("\nRetrieval Metrics:")

    for metric, score in retrieval_metrics.items():
        print(f"{metric.upper()}: {score:.2f}")


if __name__ == "__main__":
    run_evaluation()


# RAG Evaluation Metrics:
# They are measurements used to determine how well different components of a RAG system perform.


# calculate_retrieval_metrics() - calculates Precision, Recall, and MRR using retrieved document IDs and ground-truth IDs.

# evaluate_llm_metric() - evaluates three different dimensions using the same LLM judge.

# run_evaluation() - executes all six metrics and produces one consolidated report.
