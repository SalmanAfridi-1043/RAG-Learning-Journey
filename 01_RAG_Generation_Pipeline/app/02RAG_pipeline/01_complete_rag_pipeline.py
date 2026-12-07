from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.openai_llm import model


# 1. User query
question = "What are the main applications of Python?"


# 2. Simulated retrieved documents
retrieved_docs = [
    Document(
        page_content="Python is widely used in artificial intelligence and machine learning.",
        metadata={"source": "python_ai.txt"},
    ),
    Document(
        page_content="Python is used in web development through frameworks like Django and Flask.",
        metadata={"source": "python_web.txt"},
    ),
    Document(
        page_content="Python is commonly used for automation and data analysis.",
        metadata={"source": "python_automation.txt"},
    ),
]


# 3. Prepare context by getting the important text only
context = "\n\n".join(
    f"Source: {doc.metadata['source']}\nContent: {doc.page_content}"
    for doc in retrieved_docs
)


# 4. Create RAG prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a reliable RAG assistant.

            Instructions:
            - Answer using only the provided context.
            - Do not invent information.
            - If information is missing, say so.
            - Include relevant source filenames.

            Retrieved Context:
            {context}
            """,
        ),
        ("human", "{question}"),
    ]
)


# 5. Create generation chain
chain = prompt | model | StrOutputParser()


# 6. Generate answer
response = chain.invoke({"context": context, "question": question})


# 7. Display answer and sources
print("\nUSER QUESTION : ", question)

print("\nGENERATED ANSWER : ", response)

print("\nRETRIEVED SOURCES : ")

for doc in retrieved_docs:
    print("-", doc.metadata["source"])


# A complete RAG pipeline connects:
# 1. User Query — Receives the user's question.
# 2. Retrieved Context — Receives relevant documents from the retriever.
# 3. Context Preparation — Combines retrieved documents into readable text.
# 4. Prompt Construction — Injects context and question into a prompt.
# 5. LLM Generation — Generates an answer.
# 6. Source Attribution — Provides references to retrieved documents.
