"""
Shared, provider-agnostic LLM configuration.
================================================

One module, two backends:
  - LLM_PROVIDER=ollama  -> runs locally via Ollama (private, free, offline)
  - LLM_PROVIDER=groq    -> free cloud API (used for deployed demos)

Both Ollama and Groq expose an OpenAI-compatible API, so we use a single
`openai` SDK client pointed at different base URLs. This means the *exact same
code* runs locally for development and in the cloud for deployment — the only
difference is two environment variables.

Usage (from any project):
    from llm_config import get_client, get_model, get_embedding_model

    client = get_client()                # openai.OpenAI instance
    model = get_model()                  # "llama3.1" or "llama-3.3-70b-versatile"

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
    )
"""
from __future__ import annotations

import os
from functools import lru_cache

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # python-dotenv optional; env vars may be set in the environment already
    pass


# ---------------------------------------------------------------------------
# Provider resolution
# ---------------------------------------------------------------------------
VALID_PROVIDERS = {"ollama", "groq"}


def get_provider() -> str:
    """Active provider: 'ollama' (default) or 'groq'."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider not in VALID_PROVIDERS:
        raise ValueError(
            f"LLM_PROVIDER='{provider}' is invalid. Use one of {VALID_PROVIDERS}."
        )
    return provider


def get_model() -> str:
    """Model name for the active provider."""
    provider = get_provider()
    if provider == "ollama":
        return os.getenv("LLM_MODEL_OLLAMA", "llama3.1")
    return os.getenv("LLM_MODEL_GROQ", "llama-3.3-70b-versatile")


# ---------------------------------------------------------------------------
# OpenAI-compatible client (works for both Ollama & Groq)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_client():
    """Return a configured `openai.OpenAI` client for the active provider.

    Ollama:  base_url=http://localhost:11434/v1, dummy key
    Groq:    base_url=https://api.groq.com/openai/v1, real GROQ_API_KEY
    """
    from openai import OpenAI  # imported lazily so config import stays cheap

    provider = get_provider()

    if provider == "ollama":
        return OpenAI(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",  # required by the SDK, ignored by Ollama
        )

    # Groq
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Get a free key at "
            "https://console.groq.com/keys and add it to .env"
        )
    return OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Embeddings (free, local, portable — Groq has no embeddings endpoint)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_embedding_function():
    """Return a ChromaDB-compatible embedding function backed by
    sentence-transformers (all-MiniLM-L6-v2).

    Why not Groq/Ollama embeddings?
      - Groq does not expose an embeddings API (chat completions only).
      - sentence-transformers is free, runs offline, is tiny (~80 MB), and
        works identically in local dev and in the deployed demo. This keeps
        the RAG pipeline portable across providers.
    """
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


# ---------------------------------------------------------------------------
# Convenience: print the active setup (handy for debugging / Streamlit sidebar)
# ---------------------------------------------------------------------------
def describe() -> str:
    """Human-readable summary of the active LLM configuration."""
    provider = get_provider()
    model = get_model()
    if provider == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return f"Ollama (local) | model: {model} | {base}"
    return f"Groq (cloud)   | model: {model} | api.groq.com"


if __name__ == "__main__":
    print(describe())
