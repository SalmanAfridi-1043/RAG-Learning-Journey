from app.core.openai_llm import model


# 1. Retrieved context
context = """
LangChain is a framework for building applications
powered by large language models.

It supports prompt templates, chains, agents,
and retrieval systems.
"""


# 2. User question
question = "What is LangChain, and who originally created it?"


# 3. Hallucination-resistant prompt
prompt = f"""
You are a reliable RAG assistant.

Follow these rules:
1. Answer using only the provided context.
2. Do not use external or previously learned knowledge.
3. Do not invent facts or information.
4. If information is missing, explicitly say so.
5. Keep your answer relevant to the question.

Retrieved Context:
{context}

User Question:
{question}

Answer:
"""


# 4. Generate response
response = model.invoke(prompt)


print("\nGenerated Answer : ")
print(response.content)
