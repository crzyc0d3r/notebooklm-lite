"""Text -> vector embedders (local-first, zero-download by default).

Backends
--------
1. ``HashedNGramEmbedder`` (default)
   Deterministic "feature hashing": word unigrams, word bigrams and
   character trigrams are hashed into a fixed-size signed vector, with
   sublinear term-frequency weighting and L2 normalization. Pure numpy +
   hashlib. The same text produces the same vector on every machine,
   fully offline - no models, no downloads, no network. It behaves like
   a dense-packed sparse retriever: excellent for keyword-ish queries,
   decent for light paraphrase (char trigrams help), and it keeps the
   cosine machinery downstream identical to a neural embedder's.

2. ``SentenceTransformerEmbedder`` (optional)
   If the ``sentence-transformers`` package is installed it is picked up
   automatically (``EMBEDDINGS_BACKEND=auto``). Force a backend with
   ``EMBEDDINGS_BACKEND=hash`` or ``EMBEDDINGS_BACKEND=sentence-transformers``.
   Note: the first use of a given model may download weights; the hashed
   backend never touches the network.

The vector store records which embedder built the index; mixing backends
without rebuilding is refused with a clear error.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np

import config

_TOKEN_RE = re.compile(r"[a-z0-9]+")

HASH_DIM = 512


@lru_cache(maxsize=250_000)
def _bucket(feature: str, dim: int) -> Tuple[int, float]:
    """Stable (index, sign) for a feature string. blake2b, not hash()."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


class HashedNGramEmbedder:
    """Deterministic hashed n-gram embedder. No models, no downloads."""

    def __init__(self, dim: int = HASH_DIM):
        self.dim = dim
        self.name = f"hashed-ngram-v1-d{dim}"

    def _features(self, text: str) -> Counter:
        tokens = _TOKEN_RE.findall(text.lower())
        feats: Counter = Counter()
        for tok in tokens:
            feats[f"w:{tok}"] += 1.0
        for a, b in zip(tokens, tokens[1:]):
            feats[f"b:{a} {b}"] += 0.8
        for tok in tokens:
            if len(tok) > 3:
                padded = f"^{tok}$"
                for i in range(len(padded) - 2):
                    feats[f"c:{padded[i:i + 3]}"] += 0.4
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text).items():
                index, sign = _bucket(feature, self.dim)
                out[row, index] += sign * (1.0 + math.log(weight))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return out / norms

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class SentenceTransformerEmbedder:
    """Optional neural backend (pip install sentence-transformers)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = f"sentence-transformers:{model_name}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _st_installed() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except Exception:
        return False


def get_embedder(backend: str = ""):
    """Pick a backend by explicit arg, env var, or auto-detection."""
    backend = (backend or config.EMBEDDINGS_BACKEND).strip().lower()
    if backend == "auto" and _st_installed():
        return SentenceTransformerEmbedder(config.ST_MODEL)
    if backend in ("sentence-transformers", "st"):
        if not _st_installed():
            raise RuntimeError(
                "EMBEDDINGS_BACKEND=sentence-transformers, but the package is "
                "not installed. Run: pip install sentence-transformers"
            )
        return SentenceTransformerEmbedder(config.ST_MODEL)
    return HashedNGramEmbedder()


def embedder_from_name(name: str):
    """Rebuild the exact embedder an existing index was created with."""
    if name.startswith("hashed-ngram-v1"):
        dim = int(name.rsplit("-d", 1)[1]) if "-d" in name else HASH_DIM
        return HashedNGramEmbedder(dim)
    if name.startswith("sentence-transformers:"):
        model = name.split(":", 1)[1]
        if not _st_installed():
            raise RuntimeError(
                f"This index was built with {name!r}, but sentence-transformers "
                "is not installed. Install it, or delete data/index and re-add "
                "your sources to rebuild with the default embedder."
            )
        return SentenceTransformerEmbedder(model)
    raise RuntimeError(
        f"Unknown embedder {name!r} in the index manifest. "
        "Delete data/index and re-add your sources."
    )
