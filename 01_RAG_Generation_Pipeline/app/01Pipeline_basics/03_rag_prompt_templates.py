from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.openai_llm import model


# 1. Create a reusable RAG prompt template
prompt = ChatPromptTemplate(
    [
        (
            "system",
            """You are a helpful RAG assistant.
            Answer using only the provided context.

            Context:
            {context}

            If the answer is not available in the context,
            say you don't have enough information.
            """,
        ),
        ("human", "{question}"),
    ]
)


# 2. Simulated retrieved context
context = """
    Python is a high-level programming language.
    It is widely used in AI, automation, and web development.
"""


# 3. User question
question = "Where is Python commonly used?"


# 4. Create chain
chain = prompt | model | StrOutputParser()


# 5. Generate answer
response = chain.invoke({"context": context, "question": question})


print("\nAnswer : ")
print(response)
