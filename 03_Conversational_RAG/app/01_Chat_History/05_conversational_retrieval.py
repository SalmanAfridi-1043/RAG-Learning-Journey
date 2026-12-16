from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma

from app.core.llm import model
from app.core.embeddings import embeddings


# ============================================================
# 1. SAMPLE KNOWLEDGE BASE
# ============================================================

documents = [
    Document(
        page_content="""
        Retrieval-Augmented Generation (RAG) combines information
        retrieval with large language models. It retrieves relevant
        external information and uses it to generate grounded answers.
        """
    ),
    Document(
        page_content="""
        RAG provides several advantages including improved answer
        accuracy, reduced hallucinations, access to external knowledge,
        and the ability to use updated information.
        """
    ),
    Document(
        page_content="""
        A typical RAG architecture consists of document loading,
        text chunking, embeddings, vector storage, retrieval,
        and LLM-based answer generation.
        """
    ),
]


# ============================================================
# 2. CREATE VECTOR STORE AND RETRIEVER
# ============================================================

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="conversational_rag_demo",
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})


# ============================================================
# 3. CONTEXTUAL QUESTION REFORMULATION
# ============================================================

contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Given the conversation history and latest user question,
            rewrite the question as a standalone search query.

            Resolve references using previous messages.

            Do not answer the question.
            Return only the standalone query.
            """,
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)

contextualize_chain = contextualize_prompt | model | StrOutputParser()


# ============================================================
# 4. ANSWER GENERATION PROMPT
# ============================================================

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a Conversational RAG assistant.

            Answer the user's question using the retrieved context.

            Rules:
            - Use only the provided context for factual answers.
            - Use conversation history to understand the discussion.
            - Do not invent information.
            - If the answer is unavailable in the context,
              clearly say that you could not find it.
            - Give clear and relevant answers.

            Retrieved Context:

            {context}
            """,
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)

answer_chain = answer_prompt | model | StrOutputParser()


# ============================================================
# 5. CONVERSATIONAL RETRIEVAL CHAIN
# ============================================================


def conversational_retrieval_chain(
    question: str,
    chat_history: list,
) -> dict:
    """Retrieve relevant documents and generate a contextual answer."""

    # Step 1: Reformulate question using conversation history
    if chat_history:
        search_query = contextualize_chain.invoke(
            {
                "input": question,
                "chat_history": chat_history,
            }
        )
    else:
        search_query = question

    # Step 2: Retrieve relevant documents
    retrieved_docs = retriever.invoke(search_query)

    # Step 3: Format retrieved documents
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # Step 4: Generate contextual answer
    answer = answer_chain.invoke(
        {
            "input": question,
            "chat_history": chat_history,
            "context": context,
        }
    )

    # Step 5: Update conversation history
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=answer))

    return {
        "original_question": question,
        "search_query": search_query,
        "retrieved_documents": retrieved_docs,
        "answer": answer,
    }


# ============================================================
# 6. DEMONSTRATION
# ============================================================


def demo_conversational_retrieval():

    print("\n========== CONVERSATIONAL RETRIEVAL CHAIN ==========\n")

    # Existing conversation
    chat_history = [
        HumanMessage(content="What is RAG?"),
        AIMessage(
            content="RAG combines information retrieval with large language models."
        ),
    ]

    question = "What are its main advantages?"

    print("Previous Conversation:")

    for message in chat_history:
        print(f"{message.type.upper()}: {message.content}")

    print("\nLatest Question:")
    print(question)

    # Execute complete pipeline
    result = conversational_retrieval_chain(
        question,
        chat_history,
    )

    print("\nReformulated Search Query:")
    print(result["search_query"])

    print("\nRetrieved Documents:")

    for index, doc in enumerate(result["retrieved_documents"], start=1):
        print(f"\nDocument {index}:")
        print(doc.page_content.strip())

    print("\nFinal Answer:")
    print(result["answer"])

    print("\nUpdated Chat History:")
    for message in chat_history:
        print(f"{message.type.upper()}: {message.content}")

    assert result["answer"].strip()
    assert result["retrieved_documents"]
    assert len(chat_history) == 4

    print("\nConversational retrieval test passed!")


# ============================================================
# 7. EXECUTION
# ============================================================

if __name__ == "__main__":
    demo_conversational_retrieval()


# Conversational RAG pipeline:

# User Question + Chat History
#            ↓
# Contextual Question Reformulation
#            ↓
# Standalone Search Query
#            ↓
# Retriever
#            ↓
# Relevant Documents
#            ↓
# LLM + Conversation Context
#            ↓
# Contextual Answer
