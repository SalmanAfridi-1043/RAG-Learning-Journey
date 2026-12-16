from langchain_core.messages import HumanMessage, AIMessage
from app.core.llm import model


# ============================================================
# 1. QUERY REFORMULATION
# ============================================================


def reformulate_query(
    question: str,
    chat_history: list,
) -> str:
    """Reformulate a conversational question into a retrieval-ready query."""

    messages = [
        (
            "system",
            """
            You are a query reformulation assistant for a RAG system.

            Your task is to transform the user's latest question
            into a clear, standalone search query.

            Instructions:
            - Use conversation history to understand the context.
            - Resolve references such as it, they, this, and that.
            - Preserve the original intent.
            - Make the query clear and specific for document retrieval.
            - Do not answer the question.
            - Do not add unrelated information.
            - Return only the reformulated query.
            """,
        )
    ]

    messages.extend(chat_history)

    messages.append(HumanMessage(content=question))

    response = model.invoke(messages)

    return response.content.strip()


# ============================================================
# 2. DEMONSTRATION
# ============================================================


def demo_query_reformulation():

    print("\n========== QUERY REFORMULATION ==========\n")

    # Previous conversation
    chat_history = [
        HumanMessage(content="What is RAG?"),
        AIMessage(
            content="RAG stands for Retrieval-Augmented Generation. "
            "It combines information retrieval with LLM generation."
        ),
        HumanMessage(content="What are its main components?"),
        AIMessage(
            content="Its main components are document loading, "
            "chunking, embeddings, vector storage, retrieval, "
            "and answer generation."
        ),
    ]

    # Latest conversational question
    question = "How does the retrieval part work?"

    print("Conversation History:")

    for message in chat_history:
        print(f"{message.type.upper()}: {message.content}")

    print("\nOriginal Query:")
    print(question)

    # Reformulate the query
    reformulated_query = reformulate_query(
        question,
        chat_history,
    )

    print("\nReformulated Query:")
    print(reformulated_query)

    assert reformulated_query.strip()

    print("\nQuery reformulation test passed!")


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":
    demo_query_reformulation()


# Query reformulation means transforming a user's original question into a better-formulated query to improve retrieval or understanding.

# In Conversational RAG, users often ask incomplete questions that depend on previous conversation.
