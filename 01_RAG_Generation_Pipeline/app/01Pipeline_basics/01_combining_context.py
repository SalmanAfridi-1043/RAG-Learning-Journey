from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from app.core.openai_llm import model


# 1. User query
question = "What are the main benefits of machine learning?"


# 2. Simulated/ready-made retrieved documents
# Later, these will come directly from our retriever.

retrieved_docs = [
    Document(
        page_content="Machine learning allows computers to learn patterns from data."
    ),
    Document(
        page_content="Machine learning is used for prediction, automation, and recommendation systems."
    ),
    Document(
        page_content="Machine learning can also help detect fraudulent activities."
    ),
]


# 3. Combine retrieved documents into context by joining them
context = "\n\n".join(doc.page_content for doc in retrieved_docs)


# 4. Create prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Answer the user's question using the provided context.

            Context:
            {context}
            """,
        ),
        ("human", "{question}"),
    ]
)


# 5. Create generation chain
chain = prompt | model | StrOutputParser()


# 6. Pass context and question together
response = chain.invoke({"context": context, "question": question})


print("\nGenerated Answer:\n")
print(response)


# What is Augmentation in RAG:
# Augmentation in RAG (Retrieval-Augmented Generation) refers to the process of enhancing the input to a language model by providing it with additional relevant information retrieved from external sources. In simple terms, it means that before the model generates an answer, it first looks up related documents or data that can help it produce a more accurate and informed response. This way, the model doesn't rely solely on its pre-trained knowledge but can also leverage up-to-date or specific information to improve its answers.

# so, the query + context = Augmentation process. The model uses the context to generate a more accurate and relevant answer to the user's question.
