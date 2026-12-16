from langchain_core.messages import HumanMessage, AIMessage
from app.core.llm import model


# ============================================================
# 1. FOLLOW-UP QUESTION HANDLING
# ============================================================


def answer_follow_up(
    question: str,
    chat_history: list,
) -> str:
    """Answer follow-up questions using previous conversation."""

    messages = [
        (
            "system",
            """
            You are a conversational AI assistant.

            Answer the user's latest question using the
            conversation history as context.

            Rules:
            - Understand references to previous messages.
            - Maintain conversational continuity.
            - Answer the actual question.
            - If context is insufficient, ask for clarification.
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


def demo_follow_up():

    print("\n========== FOLLOW-UP QUESTIONS ==========\n")

    # Previous conversation
    chat_history = [
        HumanMessage(content="What are the main benefits of RAG?"),
        AIMessage(
            content="""
            The main benefits of RAG are:

            1. More accurate answers.
            2. Access to external knowledge.
            3. Reduced hallucinations.
            4. Updated information.
            """
        ),
    ]

    # Follow-up question
    question = "Explain the second benefit in detail."

    print("Previous Conversation:")

    for message in chat_history:
        print(f"{message.type.upper()}: {message.content.strip()}")

    print(f"\nFollow-up Question: {question}")

    # Generate contextual answer
    answer = answer_follow_up(
        question,
        chat_history,
    )

    print("\nAssistant Response:")
    print(answer)

    assert answer.strip()

    print("\nFollow-up question test passed!")


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":
    demo_follow_up()
