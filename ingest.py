"""Ingestion: turn heterogeneous sources into normalized, chunked,
embedded documents inside the vector store.

Source types
    file     .txt / .md / .rst / .html, plus best-effort .pdf text
    url      fetched with requests, cleaned by a stdlib HTML-to-text parser
    youtube  transcript via the optional youtube-transcript-api package

Every source becomes a normalized document (saved to data/sources/ as
JSON: full text + provenance), which is then chunked, embedded and
written to the vector store. Re-adding the same source replaces its old
chunks instead of duplicating them.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import zlib
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Optional, Tuple

import requests

import config
from chunking import chunk_text

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".text"}
HTML_EXTS = {".html", ".htm"}
INGESTIBLE_EXTS = TEXT_EXTS | HTML_EXTS | {".pdf"}


class IngestError(Exception):
    """User-facing ingestion failure (bad path, missing extra, etc.)."""


# ----------------------------------------------------------------------
# source-type detection
# ----------------------------------------------------------------------
_YT_HOST = re.compile(r"(?:youtube\.com|youtu\.be)", re.I)


def detect_type(source: str) -> str:
    if re.match(r"^https?://", source, re.I):
        return "youtube" if _YT_HOST.search(source) else "url"
    return "file"


def expand_paths(source: str) -> List[str]:
    """A directory expands to its ingestible files; anything else passes through."""
    path = Path(source)
    if path.is_dir():
        return sorted(
            str(p) for p in path.iterdir() if p.suffix.lower() in INGESTIBLE_EXTS
        )
    return [source]


# ----------------------------------------------------------------------
# HTML -> text (stdlib only)
# ----------------------------------------------------------------------
_BLOCK_TAGS = {
    "p", "div", "section", "article", "header", "footer", "li", "ul", "ol",
    "dl", "dt", "dd", "table", "tr", "br", "hr", "h1", "h2", "h3", "h4",
    "h5", "h6", "blockquote", "pre", "figure", "figcaption", "nav", "aside",
    "main", "form",
}
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "iframe", "canvas"}


class _HTMLToText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: List[str] = []
        self._title: List[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag == "title":
            self._in_title = False
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self._title.append(data)
        elif not self._skip_depth and data.strip():
            self._parts.append(data)


def html_to_text(html: str) -> Tuple[str, str]:
    """Return (title, cleaned_text) from an HTML document."""
    parser = _HTMLToText()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass  # keep whatever parsed cleanly
    title = " ".join(" ".join(parser._title).split())
    raw = "".join(parser._parts)
    lines = [" ".join(line.split()) for line in raw.split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return title, text


# ----------------------------------------------------------------------
# PDF -> text (pypdf when available, minimal stdlib fallback otherwise)
# ----------------------------------------------------------------------
_PDF_TJ = re.compile(rb"\(((?:\\.|[^\\()])*)\)\s*Tj")
_PDF_TJ_ARRAY = re.compile(rb"\[((?:\\.|[^\]])*)\]\s*TJ")
_PDF_PAREN = re.compile(rb"\(((?:\\.|[^\\()])*)\)")
_PDF_ESCAPES = {
    b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f",
    b"(": b"(", b")": b")", b"\\": b"\\",
}


def _pdf_unescape(raw: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(raw):
        ch = raw[i:i + 1]
        if ch == b"\\" and i + 1 < len(raw):
            nxt = raw[i + 1:i + 2]
            if nxt.isdigit():
                m = re.match(rb"[0-7]{1,3}", raw[i + 1:i + 4])
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
            out += _PDF_ESCAPES.get(nxt, nxt)
            i += 2
            continue
        out += ch
        i += 1
    return bytes(out)


def _pdf_fallback_text(data: bytes) -> str:
    """Best-effort text from simple PDFs using only the stdlib."""
    pieces: List[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        payload = match.group(1)
        try:
            content = zlib.decompress(payload)
        except Exception:
            content = payload
        if b"Tj" not in content and b"TJ" not in content:
            continue
        for tm in _PDF_TJ.finditer(content):
            pieces.append(_pdf_unescape(tm.group(1)).decode("latin-1", "replace"))
        for am in _PDF_TJ_ARRAY.finditer(content):
            run = [
                _pdf_unescape(pm.group(1)).decode("latin-1", "replace")
                for pm in _PDF_PAREN.finditer(am.group(1))
            ]
            if run:
                pieces.append("".join(run))
    text = " ".join(piece.strip() for piece in pieces if piece.strip())
    return re.sub(r"\s+", " ", text).strip()


def _pdf_bytes_to_text(data: bytes) -> str:
    try:  # optional, much better quality
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join(
            (page.extract_text() or "").strip() for page in reader.pages
        ).strip()
        if text:
            return text
    except Exception:
        pass
    return _pdf_fallback_text(data)


def _pdf_to_text(path: Path) -> str:
    text = _pdf_bytes_to_text(path.read_bytes())
    if len(text) < 40:
        raise IngestError(
            f"Could not extract text from {path.name}. The built-in reader only "
            "handles simple PDFs - install the optional extra for robust "
            "extraction: pip install pypdf"
        )
    return text


# ----------------------------------------------------------------------
# files
# ----------------------------------------------------------------------
def _read_text_file(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:1024]:
        raise IngestError(
            f"{path} looks like a binary file. Supported: "
            f"{', '.join(sorted(INGESTIBLE_EXTS))}"
        )
    return data.decode("utf-8", errors="replace")


# ----------------------------------------------------------------------
# URLs
# ----------------------------------------------------------------------
def _fetch_url(url: str) -> Tuple[str, str]:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; notebooklm-lite/0.1; local research tool)"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=25)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise IngestError(f"Could not fetch {url}: {exc}")
    content_type = resp.headers.get("content-type", "").lower()
    if "pdf" in content_type or url.lower().split("?")[0].endswith(".pdf"):
        text = _pdf_bytes_to_text(resp.content)
        if len(text) < 40:
            raise IngestError(
                f"{url} is a PDF the built-in reader cannot parse. Download it "
                "and add the local file with pypdf installed instead."
            )
        return url.rstrip("/").rsplit("/", 1)[-1] or url, text
    title, text = html_to_text(resp.text)
    if not text:
        raise IngestError(f"No readable text found at {url}")
    return title or url, text


# ----------------------------------------------------------------------
# YouTube (optional extra: youtube-transcript-api)
# ----------------------------------------------------------------------
_YT_ID_PATTERNS = [
    re.compile(r"[?&]v=([A-Za-z0-9_-]{6,20})"),
    re.compile(r"youtu\.be/([A-Za-z0-9_-]{6,20})"),
    re.compile(r"/shorts/([A-Za-z0-9_-]{6,20})"),
    re.compile(r"/embed/([A-Za-z0-9_-]{6,20})"),
    re.compile(r"/live/([A-Za-z0-9_-]{6,20})"),
]


def youtube_video_id(url: str) -> Optional[str]:
    for pattern in _YT_ID_PATTERNS:
        m = pattern.search(url)
        if m:
            return m.group(1)
    return None


def _fetch_youtube_transcript(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        raise IngestError(
            "YouTube ingestion needs an optional package. Install it with:\n"
            "    pip install youtube-transcript-api\n"
            "then re-run this command."
        )
    try:
        try:  # youtube-transcript-api >= 1.0
            fetched = YouTubeTranscriptApi().fetch(video_id)
            snippets = [getattr(s, "text", "") for s in fetched]
        except (TypeError, AttributeError):  # legacy API (< 1.0)
            data = YouTubeTranscriptApi.get_transcript(video_id)
            snippets = [d.get("text", "") for d in data]
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(
            f"Could not fetch a transcript for video {video_id}: {exc}"
        )
    text = re.sub(r"\s+", " ", " ".join(s.strip() for s in snippets if s.strip()))
    if not text:
        raise IngestError(f"Video {video_id} returned an empty transcript.")
    return text


# ----------------------------------------------------------------------
# normalization + pipeline
# ----------------------------------------------------------------------
def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:40] or "source"


def _source_id(name: str, origin: str, store) -> str:
    """Stable, human-readable id; hash-suffixed only on name collisions."""
    slug = _slugify(name)
    existing: dict = {}
    for meta in store.metas:
        existing.setdefault(meta.get("source_id"), meta.get("origin"))
    if slug in existing and existing[slug] != origin:
        suffix = hashlib.blake2b(origin.encode("utf-8"), digest_size=3).hexdigest()
        slug = f"{slug}-{suffix}"
    return slug


def load_source(source: str, kind: str = "auto", name: Optional[str] = None) -> dict:
    """Fetch/read one source and return a normalized document dict."""
    kind = detect_type(source) if kind == "auto" else kind
    if kind == "file":
        path = Path(source)
        if not path.exists():
            raise IngestError(f"File not found: {source}")
        ext = path.suffix.lower()
        title = ""
        if ext == ".pdf":
            text = _pdf_to_text(path)
        elif ext in HTML_EXTS:
            title, text = html_to_text(_read_text_file(path))
        else:
            text = _read_text_file(path)
        default_name = title or path.stem.replace("_", " ").replace("-", " ").strip().title()
        origin = str(path.resolve())
    elif kind == "url":
        default_name, text = _fetch_url(source)
        origin = source
    elif kind == "youtube":
        video_id = youtube_video_id(source)
        if not video_id:
            raise IngestError(f"Could not find a YouTube video id in {source}")
        text = _fetch_youtube_transcript(video_id)
        default_name = f"YouTube {video_id}"
        origin = source
    else:
        raise IngestError(f"Unknown source type {kind!r}")
    text = text.strip()
    if not text:
        raise IngestError(f"{source} produced no text")
    return {
        "source_type": kind,
        "name": (name or default_name).strip(),
        "origin": origin,
        "text": text,
    }


def ingest_source(
    source: str, store, embedder, kind: str = "auto", name: Optional[str] = None
) -> dict:
    """Full pipeline for one source: load -> normalize -> chunk -> embed -> store."""
    doc = load_source(source, kind=kind, name=name)
    source_id = _source_id(doc["name"], doc["origin"], store)
    chunks = chunk_text(doc["text"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if not chunks:
        raise IngestError(f"{source}: nothing to index after cleaning")
    vectors = embedder.embed(chunks)
    metas = [
        {
            "source_id": source_id,
            "source_name": doc["name"],
            "source_type": doc["source_type"],
            "origin": doc["origin"],
            "chunk_index": i,
            "text": chunk,
        }
        for i, chunk in enumerate(chunks)
    ]
    replaced = store.delete_source(source_id)
    store.add(vectors, metas)

    config.ensure_dirs()
    normalized = {
        "source_id": source_id,
        "name": doc["name"],
        "source_type": doc["source_type"],
        "origin": doc["origin"],
        "added_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "chars": len(doc["text"]),
        "chunks": len(chunks),
        "text": doc["text"],
    }
    (config.SOURCES_DIR / f"{source_id}.json").write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "source_id": source_id,
        "name": doc["name"],
        "type": doc["source_type"],
        "chunks": len(chunks),
        "chars": len(doc["text"]),
        "replaced": bool(replaced),
    }
