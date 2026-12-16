from langchain_openai import ChatOpenAI

from app.config.settings import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    PRIMARY_MODEL_NAME,
    FALLBACK_MODEL_NAMES,
)


def create_model(model_name: str) -> ChatOpenAI:
    """Create an OpenRouter-compatible ChatModel."""

    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is missing.")

    if not model_name:
        raise ValueError("Model name is not configured.")

    return ChatOpenAI(
        model=model_name,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )


# Primary Model
primary_model = create_model(PRIMARY_MODEL_NAME)


# Fallback Models
fallback_models = [create_model(name) for name in FALLBACK_MODEL_NAMES]


# Combined ChatModel with Fallback Support
model = (
    primary_model.with_fallbacks(fallback_models) if fallback_models else primary_model
)
