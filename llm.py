"""Answer generation with graceful degradation.

Primary backend: a local Ollama server (https://ollama.com/), model set
by OLLAMA_MODEL (default: llama3.2). Detection is a fast localhost ping,
cached per process, so nothing hangs when Ollama is not running.

Fallback: a deterministic extractive answerer that quotes the most
relevant sentences from the retrieved chunks, each tagged with its
[source#chunk] citation. Everything therefore works offline with zero
setup - the fallback is not an error state, it is a first-class mode.
"""
from __future__ import annotations

import math
import re
import sys
from typing import Dict, List, Optional, Sequence

import requests

import config

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because
    been before being below between both but by can cannot could did do does
    doing down during each few for from further had has have having he her here
    hers herself him himself his how i if in into is it its itself just me more
    most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too
    under until up very was we were what when where which while who whom why
    will with would you your yours yourself yourselves it's don't doesn't isn't
    what's there's""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def content_words(text: str) -> List[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def split_sentences(text: str, min_len: int = 25) -> List[str]:
    flat = " ".join(text.split())
    return [s.strip() for s in _SENT_SPLIT.split(flat) if len(s.strip()) >= min_len]


# ----------------------------------------------------------------------
# Ollama
# ----------------------------------------------------------------------
_OLLAMA_STATE: Dict[str, Optional[bool]] = {"available": None}


def ollama_available(force: bool = False) -> bool:
    """Cheap cached reachability check against the local Ollama server."""
    if _OLLAMA_STATE["available"] is None or force:
        try:
            resp = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=2)
            _OLLAMA_STATE["available"] = bool(resp.ok)
        except requests.RequestException:
            _OLLAMA_STATE["available"] = False
    return bool(_OLLAMA_STATE["available"])


def generate(
    prompt: str, system: Optional[str] = None, temperature: float = 0.3
) -> Optional[str]:
    """Return the local model's reply, or None if Ollama is unusable."""
    if not ollama_available():
        return None
    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if system:
        payload["system"] = system
    try:
        resp = requests.post(
            f"{config.OLLAMA_URL}/api/generate", json=payload, timeout=(5, 300)
        )
        resp.raise_for_status()
        text = (resp.json().get("response") or "").strip()
        return text or None
    except (requests.RequestException, ValueError) as exc:
        print(
            f"[llm] Ollama call failed ({exc}); using extractive fallback.",
            file=sys.stderr,
        )
        return None


def backend_label() -> str:
    if ollama_available():
        return f"ollama:{config.OLLAMA_MODEL}"
    return "extractive-fallback (no local LLM detected)"


# ----------------------------------------------------------------------
# Extractive fallback
# ----------------------------------------------------------------------
def extractive_answer(
    question: str, hits: Sequence[dict], max_sentences: int = 5
) -> str:
    """Quote the most question-relevant sentences from retrieved chunks.

    ``hits``: retrieval-ranked dicts with keys label, text, source_name.
    Sentences are scored by content-word overlap with the question
    (normalized by sentence length), with small bonuses for coming from a
    higher-ranked chunk or leading a chunk. Output keeps narrative order
    and tags every sentence with its [source#chunk] citation.
    """
    if not hits:
        return (
            "The knowledge base is empty - add sources first, e.g.\n"
            "    python cli.py add sample_corpus/*.txt"
        )
    qwords = set(content_words(question))
    scored = []
    for rank, hit in enumerate(hits):
        for pos, sent in enumerate(split_sentences(hit["text"])):
            swords = set(content_words(sent))
            if not swords:
                continue
            overlap = len(qwords & swords)
            score = (
                overlap / math.sqrt(len(swords))
                + max(0.0, 0.4 - 0.12 * rank)   # trust retrieval ranking a bit
                + (0.08 if pos == 0 else 0.0)   # lead sentences summarize well
            )
            scored.append((score, rank, pos, sent, hit["label"]))
    scored.sort(key=lambda item: -item[0])

    picked = []
    seen = set()
    for _score, rank, pos, sent, label in scored:
        key = " ".join(content_words(sent))[:120]
        if key in seen:
            continue
        seen.add(key)
        picked.append((rank, pos, sent, label))
        if len(picked) >= max_sentences:
            break
    picked.sort(key=lambda item: (item[0], item[1]))  # restore narrative order

    lines = [
        "(extractive mode - no local LLM used; quoting the most relevant passages)",
        "",
    ]
    for _rank, _pos, sent, label in picked:
        if len(sent) > 420:
            sent = sent[:417] + "..."
        lines.append(f"- {sent} [{label}]")
    lines.append("")
    lines.append("Sources:")
    seen_labels = set()
    for hit in hits:
        if hit["label"] in seen_labels:
            continue
        seen_labels.add(hit["label"])
        lines.append(f"  [{hit['label']}] {hit['source_name']}")
    return "\n".join(lines)
