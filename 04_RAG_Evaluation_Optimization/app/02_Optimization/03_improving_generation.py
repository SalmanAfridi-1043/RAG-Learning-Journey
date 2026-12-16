from app.core.llm import model


# Sample retrieved context
CONTEXT = """
Retrieval-Augmented Generation (RAG) combines information retrieval
with large language models.

First, the system retrieves relevant documents from a knowledge base.
Next, the retrieved documents are provided to the language model
as context.

The language model uses this context to generate an answer.
This helps reduce hallucinations and improves factual accuracy.
"""


# Test questions
QUESTIONS = [
    "How does a RAG system generate answers?",
    "Who invented Retrieval-Augmented Generation?",
]


# 1. Basic generation
def basic_generation(question: str, context: str) -> str:

    prompt = f"""
        Answer the following question:

        Context:
        {context}

        Question:
        {question}
    """

    response = model.invoke(prompt)

    return response.content


# 2. Improved generation
def improved_generation(question: str, context: str) -> str:

    prompt = f"""
    You are a reliable question-answering assistant.

    Your task is to answer the user's question using ONLY
    the information provided in the context.

    Follow these instructions:

    1. Use only the provided context.
    2. Do not introduce external information.
    3. Do not invent facts or assumptions.
    4. If the context does not contain the answer,
       clearly respond:
       "I don't have enough information in the provided context."
    5. Keep your answer clear, concise, and relevant.
    6. Avoid unnecessary explanations.

    ---------------- CONTEXT ----------------

    {context}

    -----------------------------------------

    Question:
    {question}

    Answer:
    """

    response = model.invoke(prompt)

    return response.content


# 3. Compare both approaches
def compare_generation():

    for question in QUESTIONS:
        print("\n" + "=" * 60)
        print(f"QUESTION: {question}")
        print("=" * 60)

        print("\n--- BASIC GENERATION ---")

        basic_answer = basic_generation(question=question, context=CONTEXT)

        print(basic_answer)

        print("\n--- IMPROVED GENERATION ---")

        improved_answer = improved_generation(question=question, context=CONTEXT)

        print(improved_answer)

        print("\n" + "-" * 60)


if __name__ == "__main__":
    compare_generation()


# Improving Generation means optimizing how an LLM generates answers using the retrieved context in a RAG pipeline.

# Even when retrieval works correctly, an LLM can still:
# - Generate incorrect or hallucinated information.
# - Ignore important retrieved context.
# - Provide unnecessarily lengthy answers.
# - Answer questions that the context doesn't support.
# - Produce inconsistent responses.


# We implemented three main functions.

# 1. basic_generation()
# - Uses a simple prompt.
# - Provides context and question.
# - Doesn't establish strict rules for answering.

# 2. improved_generation()
# Introduces prompt optimization:
# - Context-only answering.
# - Hallucination prevention.
# - Clear instructions.
# - Fallback response when information is unavailable.
# - Concise answers.

# 3. compare_generation()
# - Runs both generation approaches.
# - Uses identical questions and context.
# - Displays their responses for comparison.
