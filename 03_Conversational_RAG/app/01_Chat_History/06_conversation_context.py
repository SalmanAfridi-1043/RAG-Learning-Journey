from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.core.llm import model


# ============================================================
# 1. CONVERSATIONAL PROMPT
# ============================================================

conversation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful conversational AI assistant.

            Maintain the context of the conversation.

            Instructions:
            - Understand previous user and assistant messages.
            - Resolve references to earlier topics.
            - Maintain continuity across multiple turns.
            - Do not unnecessarily repeat previous answers.
            - Ask for clarification when context is insufficient.
            """,
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)


# ============================================================
# 2. CONVERSATION MANAGER
# ============================================================


class ConversationManager:
    def __init__(self):

        self.chat_history = []

        self.conversation_chain = conversation_prompt | model

    def chat(self, question: str) -> str:
        """Process a question while maintaining conversation context."""

        response = self.conversation_chain.invoke(
            {
                "chat_history": self.chat_history,
                "question": question,
            }
        )

        answer = response.content

        # Update conversation history
        self.chat_history.append(HumanMessage(content=question))

        self.chat_history.append(AIMessage(content=answer))

        return answer

    def get_history(self):
        """Return the complete conversation history."""

        return self.chat_history

    def clear_history(self):
        """Reset the conversation."""

        self.chat_history.clear()


# ============================================================
# 3. DEMONSTRATION
# ============================================================


def demo_conversation_context():

    print("\n========== MAINTAINING CONVERSATION CONTEXT ==========\n")

    conversation = ConversationManager()

    questions = [
        "What is RAG?",
        "What are its main benefits?",
        "Explain the first benefit with an example.",
    ]

    # Multiple conversation turns
    for index, question in enumerate(questions, start=1):
        print(f"\nUSER {index} : {question}")

        answer = conversation.chat(question)

        print(f"\nASSISTANT {index} : {answer}")

    # Display complete conversation
    print("\n========== COMPLETE CONVERSATION ==========")

    history = conversation.get_history()

    for message in history:
        print(f"\n{message.type.upper()}: {message.content}")

    print("\nTotal conversation messages:", len(history))

    # Clear conversation
    conversation.clear_history()

    print("\nConversation history cleared successfully!")

    print("\nConversation context test passed!")


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":
    demo_conversation_context()


# What is Maintaining Conversation Context?

# It means preserving relevant information from previous interactions so the LLM can understand and respond consistently throughout a conversation.
