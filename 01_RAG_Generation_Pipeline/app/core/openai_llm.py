import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL")


def create_model(model_name: str):

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
    )


# Primary model
primary_model = create_model(os.getenv("OPENROUTER_MODEL_1"))

# Fallback models
fallback_model_1 = create_model(os.getenv("OPENROUTER_MODEL_2"))
fallback_model_2 = create_model(os.getenv("OPENROUTER_MODEL_3"))
fallback_model_3 = create_model(os.getenv("OPENROUTER_MODEL_4"))
fallback_model_4 = create_model(os.getenv("OPENROUTER_MODEL_5"))
fallback_model_5 = create_model(os.getenv("OPENROUTER_MODEL_6"))
fallback_model_6 = create_model(os.getenv("OPENROUTER_MODEL_7"))
fallback_model_7 = create_model(os.getenv("OPENROUTER_MODEL_8"))


# Combined ChatModel interface
model = primary_model.with_fallbacks(
    [
        fallback_model_1,
        fallback_model_2,
        fallback_model_3,
        fallback_model_4,
        fallback_model_5,
        fallback_model_6,
        fallback_model_7,
    ]
)
