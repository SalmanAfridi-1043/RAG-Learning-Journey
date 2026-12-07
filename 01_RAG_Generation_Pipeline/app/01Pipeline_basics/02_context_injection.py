from app.core.openai_llm import model


# 1. Retrieved context
context = """
Our company offers a 30-day refund policy.
Customers can request a refund within 30 days
of purchasing a product.

Refund requests must include the original
purchase receipt.
"""


# 2. User question
question = "How many days do customers have to request a refund?"


# 3. Inject context into the prompt
prompt = f"""
            You are a helpful assistant.

            Use the following context to answer the question.

            CONTEXT:
            {context}

            QUESTION:
            {question}

            ANSWER:
        """


# 4. Send the complete prompt to the LLM
response = model.invoke(prompt)


print("\nGenerated Answer : ")
print(response.content)


# Combining Retrieved Context with User Queries: Preparing the question and retrieved documents together by combining them.

# Context Injection: Placing that prepared context and query into the prompt sent to the LLM.
