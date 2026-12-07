from langchain_core.documents import Document

from app.core.openai_llm import model


# 1. Simulated retrieved documents
retrieved_docs = [
    Document(
        page_content="Python is widely used in artificial intelligence and machine learning.",
        metadata={"source": "python_ai.txt"},
    ),
    Document(
        page_content="Python is also used for web development with frameworks like Django and Flask.",
        metadata={"source": "python_web.txt"},
    ),
]


# 2. Prepare context with source information
context = "\n\n".join(
    f"""
    Source: {doc.metadata["source"]}
    Content: {doc.page_content}
    """
    for doc in retrieved_docs
)


# 3. User question
question = "What are the main uses of Python?"


# 4. Generate answer with source references
prompt = f"""
    You are a helpful RAG assistant.

    Answer using only the provided context.

    For each important claim, mention its source filename.

    Context:
    {context}

    Question:
    {question}

    Provide a clear answer with source references.
    """


response = model.invoke(prompt)


print("\nGenerated Answer : ")
print(response.content)


# Source Attribution means identifying which retrieved documents support the generated answer.

# Citations are references included in an answer to show where specific information came from.

# Example:
# Python is used in AI, machine learning, and web development.
# Sources: [Document 1], [Document 2]
