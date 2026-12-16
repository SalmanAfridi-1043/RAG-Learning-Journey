from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import model


# 1. Faithfulness Evaluation Prompt
faithfulness_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        You are an expert RAG evaluation judge.

        Your task is to evaluate Faithfulness.

        Check whether every factual claim in the
        generated answer is supported by the context.

        Rules:
        - Use ONLY the provided context as evidence.
        - Do not use external knowledge.
        - Identify unsupported or contradictory claims.
        - Do not evaluate answer relevance or writing quality.

        Scoring criteria:
        5 = All claims are fully supported.
        4 = Almost all claims are supported.
        3 = Some claims are unsupported.
        2 = Most claims are unsupported.
        1 = Almost no claims are supported.
        0 = Completely unsupported or contradictory.

        Return your evaluation in this format:

        Score: [0-5]
        Supported Claims: [List supported claims]
        Unsupported Claims: [List unsupported claims]
        Reason: [Short explanation]
        """,
        ),
        (
            "human",
            """
        Retrieved Context:
        {context}

        Generated Answer:
        {answer}
        """,
        ),
    ]
)


# 2. Faithfulness Evaluator
def evaluate_faithfulness(
    context: str,
    answer: str,
) -> str:

    chain = faithfulness_prompt | model

    result = chain.invoke(
        {
            "context": context,
            "answer": answer,
        }
    )

    return result.content


# 3. Test Cases
evaluation_cases = [
    {
        "name": "Fully Faithful Answer",
        "context": (
            "RAG combines information retrieval "
            "with language generation. "
            "It allows LLMs to use external knowledge."
        ),
        "answer": (
            "RAG combines retrieval with generation "
            "and allows LLMs to use external knowledge."
        ),
    },
    {
        "name": "Unfaithful Answer",
        "context": ("RAG combines information retrieval with language generation."),
        "answer": (
            "RAG combines retrieval with generation. It was invented by Google in 2015."
        ),
    },
    {
        "name": "Partially Faithful Answer",
        "context": (
            "ChromaDB is an open-source vector database. "
            "It supports storing and searching embeddings."
        ),
        "answer": (
            "ChromaDB is an open-source vector database. "
            "It supports searching embeddings and "
            "was created by Microsoft."
        ),
    },
]


# 4. Main Execution

for index, case in enumerate(evaluation_cases, start=1):
    print("\n" + "=" * 55)
    print(f"TEST CASE {index}: {case['name']}")
    print("=" * 55)

    print(f"\nContext:\n{case['context']}")
    print(f"\nAnswer:\n{case['answer']}")

    evaluation = evaluate_faithfulness(
        context=case["context"],
        answer=case["answer"],
    )

    print("\nFaithfulness Evaluation:")
    print(evaluation)


# Faithfulness measures whether the generated answer is supported by the retrieved context.

# In simple words: Is the LLM answering based on the provided documents, or is it making things up?


# Retrieval Quality - Did we retrieve relevant documents?
# Answer Relevance - Does the answer address the question?
# Faithfulness - Is the answer supported by the context?
