#!/usr/bin/env python3
"""notebooklm-lite - a local-first research companion CLI.

    python cli.py add sample_corpus/*.txt
    python cli.py add https://example.com/article
    python cli.py add "https://www.youtube.com/watch?v=VIDEO_ID"
    python cli.py ask "What does the product do?"
    python cli.py chat
    python cli.py podcast --no-tts
    python cli.py status
"""
from __future__ import annotations

import argparse
import sys

import config
import ingest
import llm
import podcast as podcast_mod
from chat import answer_question, run_repl
from embeddings import embedder_from_name, get_embedder
from memory import Memory
from vectorstore import VectorStore


def open_store_and_embedder():
    """Open the persistent store and the embedder it was built with."""
    config.ensure_dirs()
    store = VectorStore(config.INDEX_DIR)
    if store.embedder_name:
        embedder = embedder_from_name(store.embedder_name)
    else:
        embedder = get_embedder()
        store.bind_embedder(embedder.name, embedder.dim)
    return store, embedder


# ----------------------------------------------------------------------
# subcommands
# ----------------------------------------------------------------------
def cmd_add(args) -> int:
    store, embedder = open_store_and_embedder()
    successes = failures = 0
    single = len(args.sources) == 1
    for raw in args.sources:
        if args.type in ("auto", "file") and ingest.detect_type(raw) == "file":
            expanded = ingest.expand_paths(raw)
        else:
            expanded = [raw]
        for source in expanded:
            try:
                info = ingest.ingest_source(
                    source,
                    store,
                    embedder,
                    kind=args.type,
                    name=args.name if single and len(expanded) == 1 else None,
                )
            except ingest.IngestError as exc:
                print(f"[add] FAILED {source}: {exc}")
                failures += 1
                continue
            verb = "re-indexed" if info["replaced"] else "indexed"
            print(
                f"[add] {verb} {info['name']} ({info['type']}) -> "
                f"{info['chunks']} chunks, {info['chars']} chars, id={info['source_id']}"
            )
            successes += 1
    print(
        f"[add] done: {successes} source(s) indexed, {failures} failed. "
        f"Total chunks in store: {store.count}"
    )
    return 1 if failures and not successes else 0


def cmd_ask(args) -> int:
    store, embedder = open_store_and_embedder()
    memory = Memory()
    memory.log_turn("user", args.question, session="ask")
    answer, hits, backend = answer_question(
        args.question, store, embedder, memory=memory, k=args.k
    )
    print(f"Q: {args.question}")
    print(f"[backend: {backend}]")
    print()
    print(answer)
    if hits and "Sources:" not in answer:
        print()
        print("Sources:")
        for hit in hits:
            print(f"  [{hit['label']}] {hit['source_name']}")
    memory.log_turn(
        "assistant", answer, citations=[h["label"] for h in hits], session="ask"
    )
    return 0


def cmd_chat(args) -> int:
    store, embedder = open_store_and_embedder()
    run_repl(store, embedder, Memory(), k=args.k)
    return 0


def cmd_podcast(args) -> int:
    store, _embedder = open_store_and_embedder()
    try:
        result = podcast_mod.make_podcast(store, k=args.chunks, tts=args.tts)
    except RuntimeError as exc:
        print(f"[podcast] {exc}")
        return 1
    print(result["markdown"])
    print(f"[podcast] script saved to {result['script_path']} (backend: {result['backend']})")
    if args.tts:
        if result["audio_path"]:
            print(f"[podcast] audio saved to {result['audio_path']}")
    else:
        print(
            "[podcast] audio skipped. Re-run with --tts (after "
            "pip install pyttsx3) to render a WAV."
        )
    return 0


def cmd_status(_args) -> int:
    config.ensure_dirs()
    store = VectorStore(config.INDEX_DIR)
    print("notebooklm-lite status")
    print("=" * 46)
    print(f"data dir       : {config.DATA_DIR}")
    print(f"indexed chunks : {store.count}")
    print(f"embedder       : {store.embedder_name or '(set on first add; default is the hashed n-gram embedder)'}")
    sources = store.sources()
    if sources:
        print(f"sources        : {len(sources)}")
        for sid, info in sources.items():
            print(f"  - [{sid}] {info['name']} ({info['type']}, {info['chunks']} chunks)")
    else:
        print("sources        : none - run: python cli.py add sample_corpus/*.txt")
    reachable = llm.ollama_available(force=True)
    state = "reachable" if reachable else "not detected"
    print(f"ollama         : {state} at {config.OLLAMA_URL} (model: {config.OLLAMA_MODEL})")
    print(f"answer backend : {llm.backend_label()}")
    mem = Memory().stats()
    print(
        f"memory         : {mem['turns']} turns across {mem['sessions']} session(s), "
        f"{mem['preferences']} preference(s), in {mem['path']}"
    )
    return 0


# ----------------------------------------------------------------------
# parser / entry point
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="notebooklm-lite: a local-first NotebookLM-style research companion.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="ingest files, URLs, or YouTube videos")
    p_add.add_argument("sources", nargs="+", help="paths, directories, or URLs")
    p_add.add_argument(
        "--type", choices=["auto", "file", "url", "youtube"], default="auto",
        help="force a source type (default: auto-detect)",
    )
    p_add.add_argument("--name", default=None, help="display name override (single source only)")
    p_add.set_defaults(func=cmd_add)

    p_ask = sub.add_parser("ask", help="one-shot question with citations")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=5, help="chunks to retrieve (default 5)")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="interactive chat with persistent memory")
    p_chat.add_argument("-k", type=int, default=5, help="chunks to retrieve per turn")
    p_chat.set_defaults(func=cmd_chat)

    p_pod = sub.add_parser("podcast", help="generate a two-host podcast script (optional TTS)")
    p_pod.add_argument("--chunks", type=int, default=8, help="passages to weave into the episode")
    p_pod.add_argument("--tts", dest="tts", action="store_true",
                       help="render audio with pyttsx3 (optional dependency)")
    p_pod.add_argument("--no-tts", dest="tts", action="store_false",
                       help="script only (default)")
    p_pod.set_defaults(func=cmd_podcast, tts=False)

    p_status = sub.add_parser("status", help="index, backend, and memory overview")
    p_status.set_defaults(func=cmd_status)
    return parser


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")  # be kind to odd consoles
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
