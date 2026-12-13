import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"


# OpenRouter Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


# LLM Configuration
PRIMARY_MODEL_NAME = os.getenv("OPENROUTER_MODEL_1")

FALLBACK_MODEL_NAMES = [os.getenv(f"OPENROUTER_MODEL_{i}") for i in range(2, 9)]

# Filter out any None values from the fallback model names
FALLBACK_MODEL_NAMES = [name for name in FALLBACK_MODEL_NAMES if name]


# Embedding Configuration
EMBEDDING_MODEL_NAME = "openai/text-embedding-3-small"


# Retrieval Configuration
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.30"))
BROAD_QUESTION_KEYWORDS = (
    "what is this video about",
    "what is the video about",
    "what is this talk about",
    "summarize",
    "summary",
    "main idea",
    "overview",
    "key points",
    "important points",
    "main takeaways",
    "speaker teach",
)
