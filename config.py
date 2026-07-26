"""Shared configuration: filesystem layout and environment knobs.

Everything lives under the project directory by default (data/), so the
whole knowledge base is a folder you can back up, sync, or delete.
Environment variables (optionally via a .env file) override defaults.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

try:  # python-dotenv is in requirements.txt, but degrade gracefully without it
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    pass

DATA_DIR = Path(os.environ.get("NBLM_DATA_DIR", PROJECT_ROOT / "data"))
INDEX_DIR = DATA_DIR / "index"      # vector store (.npz + meta.jsonl + manifest)
SOURCES_DIR = DATA_DIR / "sources"  # normalized, LLM-ready source documents
MEMORY_DIR = DATA_DIR / "memory"    # conversation log + preferences
PODCAST_DIR = DATA_DIR / "podcast"  # generated scripts / audio

# Local LLM (optional). If an Ollama server answers here, it is used for
# chat and podcast generation; otherwise the extractive fallback kicks in.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

# Embeddings backend: "auto" (sentence-transformers when installed, else the
# built-in hashed n-gram embedder), "hash", or "sentence-transformers".
EMBEDDINGS_BACKEND = os.environ.get("EMBEDDINGS_BACKEND", "auto")
ST_MODEL = os.environ.get("ST_MODEL", "all-MiniLM-L6-v2")

# Chunking
CHUNK_SIZE = int(os.environ.get("NBLM_CHUNK_SIZE", "1100"))
CHUNK_OVERLAP = int(os.environ.get("NBLM_CHUNK_OVERLAP", "180"))


def ensure_dirs() -> None:
    """Create the data layout if it does not exist yet."""
    for directory in (DATA_DIR, INDEX_DIR, SOURCES_DIR, MEMORY_DIR, PODCAST_DIR):
        directory.mkdir(parents=True, exist_ok=True)
