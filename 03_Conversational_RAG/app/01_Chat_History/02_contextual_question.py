from langchain_core.messages import HumanMessage, AIMessage
from app.core.llm import model


# ============================================================
# 1. CONTEXTUAL QUESTION UNDERSTANDING
# ============================================================


def understand_question(
    question: str,
    chat_history: list,
) -> str:
    """Understand the latest question using conversation history."""

    messages = [
        (
            "system",
            """
            You are a contextual question understanding assistant.

            Analyze the conversation history and the latest user question.

            Rewrite the latest question into a standalone question
            that can be understood without previous conversation.

            Rules:
            - Resolve references such as it, they, this, and that.
            - Preserve the original meaning.
            - Do not answer the question.
            - If the question is already standalone, return it unchanged.
            - Return only the rewritten question.
            """,
        )
    ]

    messages.extend(chat_history)

    messages.append(HumanMessage(content=question))

    response = model.invoke(messages)

    return response.content


# ============================================================
# 2. DEMONSTRATION
# ============================================================


def demo_contextual_question():

    print("\n========== CONTEXTUAL QUESTION UNDERSTANDING ==========\n")

    # Previous conversation
    chat_history = [
        HumanMessage(content="What is LangChain?"),
        AIMessage(
            content="LangChain is a framework for building "
            "applications powered by LLMs."
        ),
    ]

    # Latest user question
    question = "What are its main features?"

    print("Previous Conversation : ")

    for message in chat_history:
        print(f"{message.type.upper()}: {message.content}")

    print(f"\nLatest Question : {question}")

    # Resolve contextual question
    standalone_question = understand_question(
        question,
        chat_history,
    )

    print("\n\nStandalone Question:")
    print(standalone_question)

    assert standalone_question.strip()

    print("\nContextual question test passed!")


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":
    demo_contextual_question()
