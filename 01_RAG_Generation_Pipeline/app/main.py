from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.openai_llm import model


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ]
)

chain = prompt | model | StrOutputParser()

# response = chain.invoke({"question": "What is the capital of Pakistan?"})

response = model.invoke("What is the capital of Pakistan?")

print(response.content)
