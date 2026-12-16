from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import model


# 1. Evaluation Prompt
evaluation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        You are an expert RAG evaluation judge.

        Your task is to evaluate Answer Relevance.

        Evaluate whether the answer directly addresses
        the user's question.

        Scoring criteria:
        5 = Completely relevant and directly answers the question.
        4 = Mostly relevant with minor unnecessary details.
        3 = Partially relevant but misses some important aspects.
        2 = Mostly irrelevant.
        1 = Barely related to the question.
        0 = Completely irrelevant.

        Do not evaluate factual correctness or faithfulness.

        Return your evaluation in this exact format:

        Score: [0-5]
        Reason: [Short explanation]
        """,
        ),
        (
            "human",
            """
        Question: {question}

        Generated Answer: {answer}
        """,
        ),
    ]
)


# 2. Answer Relevance Evaluator
def evaluate_answer_relevance(
    question: str,
    answer: str,
) -> str:

    chain = evaluation_prompt | model

    result = chain.invoke(
        {
            "question": question,
            "answer": answer,
        }
    )

    return result.content


# 3. Test Cases
evaluation_cases = [
    {
        "question": "What is RAG?",
        "answer": (
            "RAG stands for Retrieval-Augmented Generation. "
            "It combines information retrieval with "
            "LLM-based answer generation."
        ),
    },
    {
        "question": "What is RAG?",
        "answer": (
            "Python is a popular programming language used in artificial intelligence."
        ),
    },
    {
        "question": "What are the benefits of RAG?",
        "answer": (
            "RAG helps reduce hallucinations by providing "
            "relevant external information to an LLM. "
            "It also allows answers to use updated knowledge."
        ),
    },
]


# 4. Main Execution
for index, case in enumerate(evaluation_cases, start=1):
    print("\n" + "=" * 55)
    print(f"TEST CASE {index}")
    print("=" * 55)

    print(f"\nQuestion: {case['question']}")
    print(f"\nAnswer: {case['answer']}")

    evaluation = evaluate_answer_relevance(
        question=case["question"],
        answer=case["answer"],
    )

    print("\nEvaluation:")
    print(evaluation)


# Answer Relevance measures whether the generated answer actually addresses the user's question.

# In simple words: Does the answer answer what the user asked?


# New concept: LLM-as-a-Judge:
# Instead of manually evaluating every generated answer, we use LLM to assess its quality against predefined criteria.


# Remember: Answer Relevance does not measure whether an answer is factually correct. It measures whether the answer addresses the question.
