# YouTubeGPT AI

A RAG (Retrieval-Augmented Generation) chatbot for YouTube video transcripts. Ask questions about any YouTube video, get grounded answers with clickable timestamp links, and ask follow-up questions with conversation memory.

## Features
- **Transcript Ingestion:** Extracts YouTube video IDs, fetches titles (`yt-dlp`) and transcripts (`youtube-transcript-api`), and splits them into timestamp-aware chunks.
- **Duplicate-Video Detection:** Skips re-embedding and re-storing videos already present in ChromaDB.
- **Semantic Retrieval:** Filters chunks by `video_id`, `TOP_K`, and `MAX_DISTANCE` to prevent cross-video mixing and reject irrelevant queries.
- **Conversational Memory & Query Rewriting:** Rewrites follow-up questions into standalone queries using recent chat history.
- **Timestamped Answers:** Formats responses with clickable `[Watch at MM:SS](https://www.youtube.com/watch?v=...&t=...s)` links.
- **Interactive CLI:** Supports `/help`, `/switch`, `/reset`, `/clear`, `/exit`, and `/quit`.

## Tech Stack
- **Language & Package Manager:** Python 3.12+, `uv`
- **LLM & Embeddings:** OpenRouter (`langchain-openai`, `openai/text-embedding-3-small`)
- **Vector Store:** ChromaDB (`chromadb`)
- **Transcript & Metadata:** `youtube-transcript-api`, `yt-dlp`
- **Validation & Config:** `pydantic`, `python-dotenv`

## Architecture
- `app/cli.py` — Interactive terminal interface and session loop.
- `app/main.py` — High-level `process_video()` and `ask_question()` entry points.
- `app/config/settings.py` — Environment-driven paths, OpenRouter models, and retrieval settings (`TOP_K`, `MAX_DISTANCE`).
- `app/core/` — Centralized `llm.py` (primary + fallback models), `embeddings.py`, and `logging.py`.
- `app/services/` — `transcript_service.py`, `document_service.py`, `embedding_service.py`, `retrieval_service.py`, `chat_service.py`.
- `app/vectorstore/chroma_store.py` — Persistent ChromaDB client and collection helpers.
- `app/prompts/rag_prompts.py` — System prompt, query rewrite prompt, and timestamp context formatter.
- `app/utils/` — YouTube URL/title helpers and timestamp formatting.

## Setup with `uv`
```bash
uv sync
```

## Environment Variables & OpenRouter Config
Copy `.env.example` to `.env` and fill in your OpenRouter credentials:
```env
OPENROUTER_API_KEY=your_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_MODEL_1=your_primary_model
OPENROUTER_MODEL_2=your_fallback_model
TOP_K=4
MAX_DISTANCE=1.30
```

## Running the CLI
```bash
uv run python -m app.cli
```

## Retrieval Configuration & Limitations
- **`TOP_K=4`** and **`MAX_DISTANCE=1.30`** (evaluated on 36 questions across real YouTube transcripts: 100.0% hit rate, 100.0% irrelevant rejection, 62.5% partially relevant rejection, 0 cross-video leaks).
- **Limitation:** Vector distance alone cannot reliably separate *partially relevant* questions (same topic, answer missing from transcript) from *relevant* questions. `SYSTEM_PROMPT` in `app/prompts/rag_prompts.py` instructs the LLM to state when information is not available in the transcript.

## ChromaDB Persistence
Transcript chunks and embeddings are persisted locally in `data/chroma/` under the `youtube_transcripts` collection.

## Streamlit UI
> *Placeholder — Streamlit UI will be added in a future phase.*

## Troubleshooting
- **`429 Rate limit exceeded: free-models-per-day`:** OpenRouter's free-tier daily quota is exhausted. Wait for the daily reset, switch to a paid/credited OpenRouter key, or add credits in OpenRouter settings.
- **`yt-dlp` bot-check / network errors:** If YouTube blocks title fetching for an already-processed video, the CLI reads the stored title from ChromaDB (`get_video_metadata`). For new videos, it falls back to `"YouTube Video (<video_id>)"` and continues processing.
- **OpenRouter rate limits / errors:** Configure fallback models (`OPENROUTER_MODEL_2`..`8`) in `.env`; `app/core/llm.py` automatically attaches them via `.with_fallbacks()`.
