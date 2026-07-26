"""Turn the knowledge base into a two-host podcast script (+ optional TTS).

Chunk selection uses maximal marginal relevance around the corpus
centroid, so the episode covers the sources' main themes without
repeating itself. With Ollama running, the local LLM writes the
dialogue; otherwise a template engine builds a solid script directly
from the selected chunks - either way, saved to data/podcast/script.md
with [source#chunk] citations and show notes.

Audio is optional: ``--tts`` renders a WAV with pyttsx3 (fully offline),
alternating voices per host when the system has more than one.
"""
from __future__ import annotations

import re
import tempfile
import time
import wave
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import config
import llm

HOST_A = "Alex"
HOST_B = "Riley"

_QUESTION_TEMPLATES = [
    "So the notes bring up {kw}. Walk me through it.",
    "Next up: {kw}. What's the story there?",
    "Something that jumped out at me: {kw}. Why does it matter?",
    "Okay, let's dig into {kw}. Give me the short version.",
    "The sources spend real time on {kw}. What should people know?",
]
_REACTIONS = [
    "Huh - that's tidier than I expected.",
    "Right, that tracks.",
    "Nice. And it all stays local, which I appreciate.",
    "Got it. Simple once you see it laid out.",
    "That is a genuinely useful detail.",
]


def top_keywords(text: str, n: int = 2) -> List[str]:
    words = [w for w in llm.content_words(text) if len(w) > 3]
    return [w for w, _count in Counter(words).most_common(n)]


def _lead_sentences(text: str, max_chars: int = 340) -> str:
    sents = llm.split_sentences(text) or [" ".join(text.split())]
    out: List[str] = []
    total = 0
    for sent in sents:
        if out and total + len(sent) + 1 > max_chars:
            break
        out.append(sent)
        total += len(sent) + 1
    return " ".join(out)


def select_chunks(store, k: int = 8) -> List[dict]:
    """Diverse-but-central chunks via MMR around the corpus centroid."""
    picks = store.diverse_top_k(store.centroid(), k=k)
    return [
        {
            "label": f"{meta['source_id']}#{meta['chunk_index']}",
            "text": meta["text"],
            "source_name": meta.get("source_name", meta["source_id"]),
        }
        for _score, meta in picks
    ]


# ----------------------------------------------------------------------
# script builders
# ----------------------------------------------------------------------
def _template_script(picks: List[dict]) -> List[Tuple[str, str]]:
    corpus_keywords = top_keywords(" ".join(p["text"] for p in picks), 4)
    topic = ", ".join(corpus_keywords[:3]) if corpus_keywords else "your sources"
    names = ", ".join(sorted({p["source_name"] for p in picks}))
    lines: List[Tuple[str, str]] = []
    lines.append((
        HOST_A,
        "Welcome back to The Deep Dive, the show where we unpack a knowledge "
        f"base one source at a time. On today's docket: {topic}.",
    ))
    lines.append((
        HOST_B,
        f"We pulled {len(picks)} passages from: {names}. There's some genuinely "
        "good material in here - let's get into it.",
    ))
    for i, pick in enumerate(picks):
        asker, answerer = (HOST_A, HOST_B) if i % 2 == 0 else (HOST_B, HOST_A)
        kws = top_keywords(pick["text"], 2)
        kw = " and ".join(kws) if kws else pick["source_name"]
        lines.append((asker, _QUESTION_TEMPLATES[i % len(_QUESTION_TEMPLATES)].format(kw=kw)))
        lines.append((answerer, f"{_lead_sentences(pick['text'])} [{pick['label']}]"))
        if i % 2 == 0:
            lines.append((asker, _REACTIONS[(i // 2) % len(_REACTIONS)]))
    lines.append((
        HOST_A,
        "And that's our tour. The themes that kept coming back: "
        f"{', '.join(corpus_keywords) if corpus_keywords else 'see the show notes'}.",
    ))
    lines.append((
        HOST_B,
        "Every claim above is tied to a [source#chunk] citation, and the full "
        "source list is in the show notes. This episode was generated entirely "
        "on this machine - no cloud, no accounts. See you next time.",
    ))
    return lines


def _ollama_script(picks: List[dict]) -> Optional[List[Tuple[str, str]]]:
    excerpts = "\n\n".join(
        f"[{p['label']}] from \"{p['source_name']}\":\n{p['text'][:600]}"
        for p in picks
    )
    prompt = (
        "Write a two-host podcast dialogue (600-900 words) that gives an "
        "engaging audio overview of the source excerpts below.\n"
        f"Hosts: {HOST_A} (curious, asks sharp questions) and {HOST_B} "
        "(explains clearly, loves concrete details).\n"
        "Rules: every factual claim must come from the excerpts and cite its "
        "label in square brackets, e.g. [notes#2]. Alternate speakers. Format "
        f"every line exactly as '{HOST_A}: ...' or '{HOST_B}: ...' with no "
        "other narration.\n\n"
        f"Source excerpts:\n\n{excerpts}\n\nScript:"
    )
    raw = llm.generate(
        prompt,
        system="You write tight, factual, engaging two-host podcast scripts.",
        temperature=0.7,
    )
    if not raw:
        return None
    lines: List[Tuple[str, str]] = []
    pattern = re.compile(
        rf"^\s*\**\s*({HOST_A}|{HOST_B})\s*\**\s*[:\-]\s*(.+)$", re.I
    )
    for line in raw.splitlines():
        match = pattern.match(line.strip())
        if match:
            speaker = HOST_A if match.group(1).lower() == HOST_A.lower() else HOST_B
            lines.append((speaker, match.group(2).strip()))
    return lines if len(lines) >= 6 else None  # fall back on a garbled reply


def build_script(store, k: int = 8):
    if store.count == 0:
        raise RuntimeError(
            "The knowledge base is empty - add sources before generating a podcast."
        )
    picks = select_chunks(store, k=k)
    backend = "template (no local LLM used)"
    lines: Optional[List[Tuple[str, str]]] = None
    if llm.ollama_available():
        lines = _ollama_script(picks)
        if lines:
            backend = f"ollama:{config.OLLAMA_MODEL}"
    if not lines:
        lines = _template_script(picks)
    sources: dict = {}
    for pick in picks:
        sources.setdefault(pick["source_name"], []).append(pick["label"])
    keywords = top_keywords(" ".join(p["text"] for p in picks), 3)
    title = "Deep Dive: " + (", ".join(keywords).title() or "The Knowledge Base")
    return title, lines, sources, backend


def render_markdown(title, lines, sources, backend) -> str:
    out = [
        f"# {title}",
        "",
        f"_A two-host audio overview generated {time.strftime('%Y-%m-%d %H:%M')} "
        f"- script backend: {backend}. Citations point to [source#chunk]._",
        "",
    ]
    for speaker, text in lines:
        out.append(f"**{speaker}:** {text}")
        out.append("")
    out.append("---")
    out.append("")
    out.append("## Show notes - sources")
    for name, labels in sources.items():
        cited = ", ".join(f"[{label}]" for label in labels)
        out.append(f"- {name} - cited as {cited}")
    out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------
# optional TTS (pyttsx3)
# ----------------------------------------------------------------------
def _stitch_wavs(paths: List[str], out_path: Path) -> None:
    if not paths:
        raise RuntimeError("no audio segments were produced")
    with wave.open(paths[0], "rb") as first:
        params = first.getparams()
    with wave.open(str(out_path), "wb") as out:
        out.setparams(params)
        for path in paths:
            with wave.open(path, "rb") as seg:
                if seg.getparams()[:3] != params[:3]:
                    continue  # skip segments with mismatched format
                out.writeframes(seg.readframes(seg.getnframes()))


def synthesize(lines: Sequence[Tuple[str, str]], out_path: Path) -> bool:
    """Render the dialogue to a WAV with pyttsx3, one voice per host."""
    try:
        import pyttsx3
    except ImportError:
        print(
            "[tts] pyttsx3 is not installed - skipping audio. Install the "
            "optional extra:\n      pip install pyttsx3"
        )
        return False
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        voice_a = voices[0].id if voices else None
        voice_b = voices[1].id if len(voices) > 1 else voice_a
        with tempfile.TemporaryDirectory() as tmp:
            segments: List[str] = []
            for i, (speaker, text) in enumerate(lines):
                voice = voice_a if speaker == HOST_A else voice_b
                if voice:
                    engine.setProperty("voice", voice)
                seg_path = str(Path(tmp) / f"seg{i:03d}.wav")
                engine.save_to_file(text, seg_path)
                engine.runAndWait()
                if Path(seg_path).exists():
                    segments.append(seg_path)
            _stitch_wavs(segments, out_path)
        print(f"[tts] wrote {out_path}")
        print("[tts] want an MP3? ffmpeg -i podcast.wav podcast.mp3")
        return True
    except Exception as exc:
        print(
            f"[tts] audio rendering failed ({exc}). The script.md is still "
            "ready; on Linux, pyttsx3 needs the espeak system package."
        )
        return False


# ----------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------
def make_podcast(store, k: int = 8, tts: bool = False, out_dir: Optional[Path] = None) -> dict:
    config.ensure_dirs()
    target = Path(out_dir or config.PODCAST_DIR)
    target.mkdir(parents=True, exist_ok=True)
    title, lines, sources, backend = build_script(store, k=k)
    markdown = render_markdown(title, lines, sources, backend)
    script_path = target / "script.md"
    script_path.write_text(markdown, encoding="utf-8")
    result = {
        "title": title,
        "lines": lines,
        "backend": backend,
        "script_path": str(script_path),
        "audio_path": None,
        "markdown": markdown,
    }
    if tts:
        audio_path = target / "podcast.wav"
        if synthesize(lines, audio_path):
            result["audio_path"] = str(audio_path)
    return result
