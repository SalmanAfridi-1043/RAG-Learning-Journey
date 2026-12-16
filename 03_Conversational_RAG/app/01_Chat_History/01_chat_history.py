from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage


# ============================================================
# 1. CHAT HISTORY STORAGE
# ============================================================

# Each session maintains its own conversation history.
_chat_store: dict[str, InMemoryChatMessageHistory] = {}


# ============================================================
# 2. SESSION MANAGEMENT
# ============================================================


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Get existing session history or create a new one."""

    if not session_id or not session_id.strip():
        raise ValueError("Session ID cannot be empty.")

    if session_id not in _chat_store:
        _chat_store[session_id] = InMemoryChatMessageHistory()

    return _chat_store[session_id]


# ============================================================
# 3. MESSAGE MANAGEMENT
# ============================================================


def add_user_message(session_id: str, message: str) -> None:
    """Add a user message to conversation history."""

    history = get_session_history(session_id)

    # LangChain InMemoryChatMessageHistory class method
    history.add_user_message(message)


def add_ai_message(session_id: str, message: str) -> None:
    """Add an AI response to conversation history."""

    history = get_session_history(session_id)
    history.add_ai_message(message)


# ============================================================
# 4. HISTORY RETRIEVAL
# ============================================================


def get_chat_history(session_id: str) -> list[BaseMessage]:
    """Retrieve all messages from a conversation."""

    history = get_session_history(session_id)
    return list(history.messages)


# ============================================================
# 5. CLEAR HISTORY
# ============================================================


def clear_chat_history(session_id: str) -> None:
    """Clear conversation history for a session."""

    history = get_session_history(session_id)
    history.clear()


# ============================================================
# 6. DEMONSTRATION AND TESTING
# ============================================================

print("\n========== CHAT HISTORY MANAGEMENT ==========\n")

session_id = "user_001"

# Add conversation messages
add_user_message(session_id, "What is RAG?")
add_ai_message(session_id, "RAG stands for Retrieval-Augmented Generation.")

add_user_message(session_id, "What are its advantages?")
add_ai_message(session_id, "RAG provides grounded answers using external knowledge.")

# Retrieve conversation history
history = get_chat_history(session_id)

print("Conversation History:\n")

for message in history:
    print(f"{message.type.upper()}: {message.content}")

# Length of conversation history
print("\nTotal messages:", len(history))


# ============================================================
# 7. SESSION ISOLATION
# ============================================================

another_session = "user_002"

add_user_message(another_session, "What is Python?")

print("\nSession Isolation:")
print("user_001 messages:", len(get_chat_history(session_id)))
print("user_002 messages:", len(get_chat_history(another_session)))


# ============================================================
# 8. CLEAR HISTORY
# ============================================================

clear_chat_history(session_id)

print("\nAfter Clearing user_001:")
print("user_001 messages:", len(get_chat_history(session_id)))

assert len(get_chat_history(session_id)) == 0

print("\nAll chat history tests passed!")


# ============================================================
# 9. OBJECT INSPECTION
# ============================================================

print("\n========== OBJECT INSPECTION ==========\n")

# Get the actual LangChain history object
history_object = get_session_history(session_id)

print("History : ", history)
print("\nHistory : ", history_object)
print("History object:", type(history_object))
print("Your function:", type(add_user_message))
print("LangChain method:", history_object.add_user_message)
print("History messages:", history_object.messages)

# Inspect the storage dictionary
print("\nChat Store:", _chat_store)


# history_object - its a langchain InMemory class object coz its created using the get_sesion_history functions which return this class object


# InMemoryChatMessageHistory is a LangChain class that stores conversation messages in your application's RAM (memory).
