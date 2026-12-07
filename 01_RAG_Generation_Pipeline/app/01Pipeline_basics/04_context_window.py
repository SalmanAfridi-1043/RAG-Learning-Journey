from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.core.openai_llm import model


# 1. Retrieved context
context = (
    """
Python is a high-level programming language.
It is used in AI, machine learning, automation,
web development, and data science.
"""
    * 20
)


# 2. User question
question = "What is Python used for?"


# 3. Construct messages
messages = [
    SystemMessage(
        content=f"""
        Answer using the provided context.

        Context:
        {context}
        """
    ),
    HumanMessage(content=question),
]


# 4. Estimate token count
# count_tokens_approximately() - estimates the number of tokens in messages.
token_count = count_tokens_approximately(messages)

print()
print("Estimated input tokens : ", token_count)
print()


# 5. Generate response
response = model.invoke(messages)

print("\nAnswer : ")
print(response.content)



# Context Window is the maximum amount of text (measured in tokens) an LLM can process in a single interaction.

# Token: A small unit of text processed by an LLM. It can be a word, part of a word, or punctuation.

# In RAG, retrieved documents are added to the prompt. If too much context is retrieved, we may exceed the model's context window.