"""Split normalized text into overlapping, retrieval-friendly chunks.

Strategy: keep paragraphs intact where possible, fall back to sentence
splitting for long paragraphs, hard-wrap only pathological run-on text,
then greedily pack segments up to ``chunk_size`` characters. Each new
chunk is seeded with the tail of the previous one (``overlap`` chars,
cut at a word boundary) so answers that straddle a boundary are still
retrievable from a single chunk.
"""
from __future__ import annotations

import re
from typing import List

_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'A-Z0-9(])")
_WS = re.compile(r"[ \t]+")


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _hard_wrap(segment: str, width: int) -> List[str]:
    """Last resort for a single 'sentence' longer than a whole chunk."""
    words = segment.split()
    out: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for word in words:
        if cur and cur_len + len(word) + 1 > width:
            out.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(word)
        cur_len += len(word) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def _segments(text: str, chunk_size: int) -> List[str]:
    """Break text into paragraph/sentence segments, each <= chunk_size."""
    segs: List[str] = []
    for para in _PARA_SPLIT.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            segs.append(para)
            continue
        for sent in _SENT_SPLIT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= chunk_size:
                segs.append(sent)
            else:
                segs.extend(_hard_wrap(sent, chunk_size))
    return segs


def _tail(text: str, overlap: int) -> str:
    """Word-boundary-clean tail of a chunk, used to seed the next chunk."""
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    cut = tail.find(" ")
    if 0 <= cut < len(tail) - 1:
        tail = tail[cut + 1:]
    return " ".join(tail.split()).strip()


def chunk_text(text: str, chunk_size: int = 1100, overlap: int = 180) -> List[str]:
    """Return a list of overlapping chunks covering ``text`` in order."""
    text = _normalize(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    seed_in_cur = False

    for seg in _segments(text, chunk_size):
        joiner = 2 if cur else 0
        if cur and cur_len + joiner + len(seg) > chunk_size:
            chunks.append("\n\n".join(cur))
            seed = _tail(chunks[-1], overlap)
            if seed and len(seed) + 2 + len(seg) > chunk_size:
                seed = ""  # overlap would crowd out the next segment
            cur = [seed] if seed else []
            cur_len = len(seed)
            seed_in_cur = bool(seed)
            joiner = 2 if cur else 0
        cur.append(seg)
        cur_len += joiner + len(seg)

    if cur:
        fresh = cur[1:] if seed_in_cur and len(cur) > 1 else cur
        fresh_text = "\n\n".join(fresh)
        if chunks and len(fresh_text) <= max(overlap, chunk_size // 5):
            # Avoid a tiny trailing chunk: fold the new material into the
            # previous chunk instead (dropping the duplicated overlap seed).
            chunks[-1] = chunks[-1] + "\n\n" + fresh_text
        else:
            chunks.append("\n\n".join(cur))
    return chunks
