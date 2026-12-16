from langchain_openai import OpenAIEmbeddings

from app.config.settings import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    EMBEDDING_MODEL_NAME,
)


embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)
