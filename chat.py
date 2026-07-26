"""Chat with the knowledge base: retrieval + citations + memory.

Used two ways:
    - ``answer_question`` powers the one-shot ``ask`` subcommand
    - ``run_repl`` is the interactive ``chat`` subcommand

Every answer is grounded in retrieved chunks and cites them as
[source#chunk]. Every turn (user and assistant) is persisted through the
memory layer, and a compact memory rendering is folded into each prompt.
"""
from __future__ import annotations

import json
import time
from typing import List, Optional, Tuple

import config
import llm
from memory import Memory
from vectorstore import VectorStore

SYSTEM_PROMPT = (
    "You are a careful research assistant for a private, local knowledge base. "
    "Answer using ONLY the source excerpts provided. Cite the excerpt label in "
    "square brackets after each claim, e.g. [guide#2]. If the excerpts do not "
    "answer the question, say so plainly instead of guessing. Be concise."
)

HELP = """Commands:
  /help             show this help
  /sources          list indexed sources
  /prefs            show saved preferences
  /pref KEY VALUE   save a preference (e.g. /pref tone concise)
  /pref KEY -       delete a preference
  /clear            clear the persisted conversation history
  /exit or /quit    leave chat"""


def retrieve(store: VectorStore, embedder, question: str, k: int = 5) -> List[dict]:
    results = store.search(embedder.embed_one(question), k=k)
    return [
        {
            "label": f"{meta['source_id']}#{meta['chunk_index']}",
            "text": meta["text"],
            "source_name": meta.get("source_name", meta["source_id"]),
            "score": score,
        }
        for score, meta in results
    ]


def build_prompt(question: str, hits: List[dict], memory_block: str) -> str:
    parts: List[str] = []
    if memory_block:
        parts.append("Context about the user and recent conversation:\n" + memory_block)
    excerpts = "\n\n---\n\n".join(
        f"[{hit['label']}] from \"{hit['source_name']}\":\n{hit['text']}"
        for hit in hits
    )
    parts.append("Source excerpts:\n\n" + excerpts)
    example = hits[0]["label"] if hits else "source#0"
    parts.append(
        f"Question: {question}\n\n"
        f"Answer (ground every claim in the excerpts, cite like [{example}]):"
    )
    return "\n\n".join(parts)


def answer_question(
    question: str,
    store: VectorStore,
    embedder,
    memory: Optional[Memory] = None,
    k: int = 5,
) -> Tuple[str, List[dict], str]:
    """Return (answer, hits, backend). Never raises on missing LLM."""
    if store.count == 0:
        return (
            "The knowledge base is empty. Add sources first, e.g.\n"
            "    python cli.py add sample_corpus/*.txt",
            [],
            "none",
        )
    hits = retrieve(store, embedder, question, k=k)
    memory_block = memory.context_block() if memory else ""
    answer: Optional[str] = None
    backend = "extractive-fallback"
    if llm.ollama_available():
        answer = llm.generate(build_prompt(question, hits, memory_block), system=SYSTEM_PROMPT)
        if answer:
            backend = f"ollama:{config.OLLAMA_MODEL}"
    if not answer:
        answer = llm.extractive_answer(question, hits)
        backend = "extractive-fallback"
    return answer, hits, backend


def _handle_command(command: str, store: VectorStore, memory: Memory) -> bool:
    """Handle a /command; return True when the REPL should exit."""
    parts = command.split()
    cmd = parts[0].lower()
    if cmd in ("/exit", "/quit", "/q"):
        print("bye.")
        return True
    if cmd == "/help":
        print(HELP)
    elif cmd == "/sources":
        sources = store.sources()
        if not sources:
            print("no sources indexed yet.")
        for sid, info in sources.items():
            print(f"  [{sid}] {info['name']} ({info['type']}, {info['chunks']} chunks)")
    elif cmd == "/prefs":
        prefs = memory.preferences
        if prefs:
            print("preferences: " + json.dumps(prefs, indent=2))
        else:
            print("no preferences yet - set one with /pref KEY VALUE")
    elif cmd == "/pref":
        if len(parts) < 3:
            print("usage: /pref KEY VALUE   (or /pref KEY - to delete)")
        else:
            key, value = parts[1], " ".join(parts[2:])
            if value == "-":
                memory.set_preference(key, None)
                print(f"deleted preference {key!r}")
            else:
                memory.set_preference(key, value)
                print(f"saved preference {key} = {value}")
    elif cmd == "/clear":
        print(f"cleared {memory.clear_history()} logged turns.")
    else:
        print(f"unknown command {cmd} - try /help")
    return False


def run_repl(store: VectorStore, embedder, memory: Memory, k: int = 5) -> None:
    session = time.strftime("%Y%m%d-%H%M%S")
    print("notebooklm-lite chat - answers cite [source#chunk]. Type /help for commands.")
    print(f"backend: {llm.backend_label()} | indexed chunks: {store.count}")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break
        if not question:
            continue
        if question.startswith("/"):
            if _handle_command(question, store, memory):
                break
            continue
        memory.log_turn("user", question, session=session)
        answer, hits, backend = answer_question(
            question, store, embedder, memory=memory, k=k
        )
        print(f"\nassistant ({backend}):\n{answer}")
        if hits and "Sources:" not in answer:
            print("\nretrieved: " + ", ".join(f"[{h['label']}]" for h in hits))
        memory.log_turn(
            "assistant", answer, citations=[h["label"] for h in hits], session=session
        )
