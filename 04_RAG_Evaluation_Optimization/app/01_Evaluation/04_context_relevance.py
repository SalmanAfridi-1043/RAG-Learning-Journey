from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import model


# 1. Context Relevance Prompt
context_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        You are an expert RAG evaluation judge.

        Your task is to evaluate Context Relevance.

        Determine how relevant the given context is
        to answering the user's question.

        Scoring criteria:

        5 = Directly and highly relevant.
        4 = Mostly relevant.
        3 = Partially relevant.
        2 = Slightly relevant.
        1 = Almost irrelevant.
        0 = Completely irrelevant.

        Evaluate only relevance.
        Do not evaluate factual correctness.

        Return your evaluation in this exact format:

        Score: [0-5]
        Reason: [Short explanation]
        """,
        ),
        (
            "human",
            """
        User Question:
        {question}

        Retrieved Context:
        {context}
        """,
        ),
    ]
)


# 2. Context Relevance Evaluator
def evaluate_context_relevance(
    question: str,
    context: str,
) -> str:

    chain = context_prompt | model

    result = chain.invoke(
        {
            "question": question,
            "context": context,
        }
    )

    return result.content


# 3. Extract Score
def extract_score(evaluation: str) -> float:

    for line in evaluation.splitlines():
        if line.strip().lower().startswith("score:"):
            score = line.split(":", 1)[1].strip()

            return float(score.split("/")[0])

    raise ValueError("Could not extract evaluation score.")


# 4. Test Question
question = "What are the benefits of RAG?"


# Simulated Retrieved Documents
retrieved_contexts = [
    ("RAG reduces hallucinations by providing relevant external information to LLMs."),
    ("RAG allows language models to access updated external knowledge."),
    ("Python is a programming language used for web development and automation."),
    ("ChromaDB is a vector database used to store and retrieve embeddings."),
]


# 5. Main Execution
if __name__ == "__main__":
    scores = []

    for index, context in enumerate(retrieved_contexts, start=1):
        print("\n" + "=" * 55)
        print(f"DOCUMENT {index}")
        print("=" * 55)

        print(f"\nContext:\n{context}")

        evaluation = evaluate_context_relevance(
            question=question,
            context=context,
        )

        print("\nEvaluation:")
        print(evaluation)

        score = extract_score(evaluation)
        scores.append(score)

    # Calculate Average Relevance
    average_score = sum(scores) / len(scores)

    print("\n" + "=" * 55)
    print("OVERALL CONTEXT RELEVANCE")
    print("=" * 55)

    print(f"Average Score: {average_score:.2f}/5")


# # Context Relevance measures how relevant the retrieved documents are to the user's original question.

# In simple words: Does the retrieved context contain information that is useful for answering the question?


# We're evaluating each document individually instead of evaluating the entire context together.


# Metric	            What it evaluates
# Retrieval Quality	    Whether relevant documents are retrieved
# Answer Relevance	    Whether the answer addresses the question
# Faithfulness	        Whether the answer is supported by context
# Context Relevance	    Whether retrieved context is relevant to the question
