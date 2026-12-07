import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Primary model
primary_model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL_1"),
    google_api_key=api_key,
)

# Fallback models
fallback_model_1 = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL_2"),
    google_api_key=api_key,
)

fallback_model_2 = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL_3"),
    google_api_key=api_key,
)

# Combined ChatModel
model = primary_model.with_fallbacks([fallback_model_1, fallback_model_2])
