"""A tiny persistent vector store: numpy cosine similarity + JSONL metadata.

On disk (data/index/):
    index.npz      float32 matrix, one L2-normalized row per chunk
    meta.jsonl     one JSON object per row (text + provenance)
    manifest.json  embedder name/dim, row count, timestamp

The public surface is intentionally the same shape as a "real" vector DB
client - ``add``, ``search``, ``delete_source`` - so swapping in Chroma,
Qdrant, LanceDB or pgvector later is a drop-in exercise.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class VectorStore:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.metas: List[dict] = []
        self.embedder_name: Optional[str] = None
        self.dim: Optional[int] = None
        self._load()

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    @property
    def _npz_path(self) -> Path:
        return self.dir / "index.npz"

    @property
    def _meta_path(self) -> Path:
        return self.dir / "meta.jsonl"

    @property
    def _manifest_path(self) -> Path:
        return self.dir / "manifest.json"

    def _load(self) -> None:
        if not self._manifest_path.exists():
            return
        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        self.embedder_name = manifest.get("embedder")
        self.dim = manifest.get("dim")
        if self._npz_path.exists():
            self.vectors = np.load(self._npz_path)["vectors"].astype(np.float32)
        if self._meta_path.exists():
            self.metas = [
                json.loads(line)
                for line in self._meta_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if len(self.metas) != self.vectors.shape[0]:
            raise RuntimeError(
                f"Vector store looks corrupt ({self.vectors.shape[0]} vectors vs "
                f"{len(self.metas)} metadata rows). Delete {self.dir} and re-add "
                "your sources."
            )

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._npz_path, vectors=self.vectors)
        with self._meta_path.open("w", encoding="utf-8") as fh:
            for meta in self.metas:
                fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        manifest = {
            "embedder": self.embedder_name,
            "dim": self.dim,
            "count": len(self.metas),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._manifest_path.write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # embedder binding (refuse to silently mix vector spaces)
    # ------------------------------------------------------------------
    def bind_embedder(self, name: str, dim: int) -> None:
        if self.embedder_name is None:
            self.embedder_name = name
            self.dim = dim
            if self.vectors.size == 0:
                self.vectors = np.zeros((0, dim), dtype=np.float32)
        elif self.embedder_name != name:
            raise RuntimeError(
                f"Index was built with embedder {self.embedder_name!r} but the "
                f"current backend is {name!r}. Delete data/index to rebuild, or "
                "set EMBEDDINGS_BACKEND to match."
            )

    # ------------------------------------------------------------------
    # core operations
    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        return len(self.metas)

    def add(self, vectors: np.ndarray, metas: Sequence[dict]) -> None:
        if vectors.shape[0] != len(metas):
            raise ValueError("vectors and metadata rows must line up")
        vecs = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        vecs = vecs / norms
        if self.vectors.shape[0] == 0:
            self.vectors = vecs
        else:
            self.vectors = np.vstack([self.vectors, vecs])
        self.metas.extend(dict(m) for m in metas)
        self.save()

    def delete_source(self, source_id: str) -> int:
        """Remove all chunks of a source (used to re-index cleanly)."""
        keep = [i for i, m in enumerate(self.metas) if m.get("source_id") != source_id]
        removed = self.count - len(keep)
        if removed:
            if keep:
                self.vectors = self.vectors[np.array(keep, dtype=int)]
            else:
                self.vectors = np.zeros((0, self.dim or 0), dtype=np.float32)
            self.metas = [self.metas[i] for i in keep]
            self.save()
        return removed

    def _normalize_query(self, query_vec) -> np.ndarray:
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(q))
        return q / norm if norm else q

    def search(self, query_vec, k: int = 5) -> List[Tuple[float, dict]]:
        """Top-k chunks by cosine similarity: [(score, meta), ...]."""
        if self.count == 0:
            return []
        q = self._normalize_query(query_vec)
        sims = self.vectors @ q
        order = np.argsort(-sims)[: max(1, k)]
        return [(float(sims[i]), self.metas[i]) for i in order]

    def centroid(self) -> np.ndarray:
        """Normalized mean vector - a cheap 'what is this corpus about'."""
        if self.count == 0:
            return np.zeros(self.dim or 0, dtype=np.float32)
        return self._normalize_query(self.vectors.mean(axis=0))

    def diverse_top_k(
        self, query_vec, k: int = 8, lambda_: float = 0.65
    ) -> List[Tuple[float, dict]]:
        """Maximal-marginal-relevance selection: relevant but not redundant.

        Used by the podcast builder so the episode covers distinct themes
        instead of paraphrasing the same passage five times.
        """
        if self.count == 0:
            return []
        q = self._normalize_query(query_vec)
        sims = self.vectors @ q
        pool = list(np.argsort(-sims)[: max(k * 4, 24)])
        selected: List[int] = []
        while pool and len(selected) < min(k, self.count):
            best_i, best_score = pool[0], -1e9
            for i in pool:
                redundancy = 0.0
                if selected:
                    redundancy = max(
                        float(self.vectors[i] @ self.vectors[j]) for j in selected
                    )
                score = lambda_ * float(sims[i]) - (1.0 - lambda_) * redundancy
                if score > best_score:
                    best_i, best_score = i, score
            selected.append(best_i)
            pool.remove(best_i)
        return [(float(sims[i]), self.metas[i]) for i in selected]

    def sources(self) -> Dict[str, dict]:
        """Aggregate view: {source_id: {name, type, origin, chunks}}."""
        out: Dict[str, dict] = {}
        for meta in self.metas:
            sid = meta.get("source_id", "?")
            entry = out.setdefault(
                sid,
                {
                    "name": meta.get("source_name", sid),
                    "type": meta.get("source_type", "?"),
                    "origin": meta.get("origin", ""),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return out
