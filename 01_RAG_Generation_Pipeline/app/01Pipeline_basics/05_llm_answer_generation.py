from app.core.openai_llm import model


# 1. Retrieved context
context = """
LangChain is a framework for developing
applications powered by language models.

It provides tools for prompt management,
chains, agents, and retrieval systems.
"""


# 2. User question
question = "What is LangChain and what does it provide?"


# 3. Construct the RAG prompt
prompt = f"""
You are a helpful AI assistant.

Answer the question using the provided context.

Context:
{context}

Question:
{question}

Answer:
"""


# 4. Generate answer
response = model.invoke(prompt)


# 5. Display result
print("\nUser Question : ", question)

print("\nGenerated Answer : ", response.content)


# LLM Answer Generation is the process in which the LLM receives the user query and retrieved context, then generates a natural-language answer.
