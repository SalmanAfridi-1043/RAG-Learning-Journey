from app.core.openai_llm import model


# 1. Retrieved context
context = """
Python is a high-level programming language.
It is widely used in AI, automation, and web development.
"""


# 2. User question
question = "Who created Python?"


# 3. Create prompt with missing-information handling
prompt = f"""
You are a helpful RAG assistant.

Rules:
- Answer using only the provided context.
- Do not use your own knowledge.
- If the answer is not available in the context,
  clearly say that the provided documents
  do not contain this information.

Context:
{context}

Question:
{question}

Answer:
"""


# 4. Generate response
response = model.invoke(prompt)


print("\nGenerated Answer : ")
print(response.content)


# Handling Missing Information means managing situations where retrieved documents do not contain enough information to answer the user's question.

# In RAG, the LLM should not invent an answer when the retrieved context doesn't support it.
