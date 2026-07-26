# notebooklm-lite

A **local-first research companion** in the spirit of NotebookLM: feed it your
sources (text/markdown/PDF files, web pages, YouTube transcripts), then ask
questions and get answers **with citations**, keep a **persistent conversational
memory**, and generate a **two-host podcast script** from the whole knowledge
base — optionally rendered to audio. Everything runs on your machine.

**Why.** Hosted notebook tools are excellent, but your notes, sources, and
questions travel to someone else's cloud. This project keeps the entire loop —
ingestion, embeddings, retrieval, chat, memory, podcast — on local disk and
local compute. It works with **zero setup** (pure-numpy retrieval plus an
extractive answerer), and it automatically upgrades itself when better local
machinery is present: a running [Ollama](https://ollama.com/) server for real
generated answers, `sentence-transformers` for semantic embeddings, `pyttsx3`
for offline text-to-speech.

## Code map

| File | Role |
|---|---|
| `cli.py` | Entry point — `add`, `ask`, `chat`, `podcast`, `status` subcommands |
| `config.py` | Paths and environment (`.env`) in one place; `data/` layout |
| `ingest.py` | Source loaders (files, URLs via requests + stdlib HTML-to-text, YouTube transcripts, best-effort PDF), normalization, and the ingest pipeline |
| `chunking.py` | Paragraph/sentence-aware splitting into overlapping chunks |
| `embeddings.py` | Default: deterministic hashed n-gram embedder (numpy only, offline, no downloads). Optional: `sentence-transformers`, auto-detected |
| `vectorstore.py` | Cosine-similarity store persisted as `.npz` + JSONL + manifest, with MMR diverse selection |
| `memory.py` | JSONL conversation log + preferences dict, folded into every prompt |
| `llm.py` | Ollama HTTP client with fast reachability check, plus the extractive citation-rich fallback answerer |
| `chat.py` | Retrieval → prompt → answer with `[source#chunk]` citations; interactive REPL with `/pref`, `/sources`, `/clear` |
| `podcast.py` | Two-host script from MMR-selected chunks (LLM or template), saved to `data/podcast/script.md`; optional pyttsx3 TTS to WAV |
| `sample_corpus/heliograph_overview.txt` | Fictional product doc so the demo runs instantly |
| `sample_corpus/heliograph_questions.txt` | Fictional product FAQ, same purpose |
| `requirements.txt` | Core deps: numpy, requests, python-dotenv |
| `optional-requirements.txt` | Extras: sentence-transformers, youtube-transcript-api, pyttsx3 |
| `.env.example` | `OLLAMA_MODEL=llama3.2` and other optional knobs |
| `.gitignore` | Keeps `data/`, `.env`, caches, and audio out of git |

## How it flows

```mermaid
flowchart LR
    subgraph SRC[Sources]
        F["Files (.txt / .md / .pdf)"]
        U["Website URLs"]
        Y["YouTube transcripts"]
    end
    F --> N["Normalize"]
    U --> N
    Y --> N
    N --> C["Chunk with overlap"]
    C --> E["Embed (hashed n-gram or sentence-transformers)"]
    E --> V[("Vector store: .npz + JSONL")]
    Q["Your question"] --> R["Top-k cosine retrieval"]
    V --> R
    M[("Memory: conversations.jsonl + preferences.json")] --> B["Prompt builder"]
    R --> B
    B --> D{"Ollama reachable?"}
    D -- yes --> O["Local LLM answer"]
    D -- no --> X["Extractive fallback"]
    O --> A["Answer + citations"]
    X --> A
    A --> M
    V -- "MMR diverse chunks" --> P["Podcast script (+ optional TTS)"]
```

## Quickstart

```bash
pip install -r requirements.txt

# 1) ingest the bundled demo corpus (two fictional product docs)
python cli.py add sample_corpus/*.txt

# 2) ask a question — the answer cites [source#chunk]
python cli.py ask "What does the product do?"

# 3) generate the two-host podcast script (data/podcast/script.md)
python cli.py podcast --no-tts

# 4) chat interactively; memory persists across sessions
python cli.py chat
#    try: /pref tone concise    then ask a question, /exit to leave

# see what's indexed and which backends are active
python cli.py status
```

Adding your own sources:

```bash
python cli.py add notes.md paper.txt manual.pdf     # files (or a directory)
python cli.py add https://example.com/article       # web page
python cli.py add "https://www.youtube.com/watch?v=VIDEO_ID"   # needs youtube-transcript-api
```

Re-adding a source replaces its old chunks instead of duplicating them.

## Leveling up (all optional)

- **Real generated answers** — install [Ollama](https://ollama.com/), run
  `ollama pull llama3.2`, and keep the server running. The app detects it
  automatically; pick a different model with `OLLAMA_MODEL` in `.env`.
- **Semantic embeddings** — `pip install sentence-transformers`. Auto-detected.
  The index records which embedder built it, so after switching backends delete
  `data/index/` and re-add your sources (mixing vector spaces is refused with a
  clear error). Note: the first use of a model may download weights.
- **YouTube** — `pip install youtube-transcript-api`.
- **Podcast audio** — `pip install pyttsx3`, then `python cli.py podcast --tts`
  renders `data/podcast/podcast.wav` fully offline (on Linux you also need the
  `espeak` system package). Convert with `ffmpeg -i podcast.wav podcast.mp3`.
- **Better PDFs** — `pip install pypdf`. Without it, a small built-in reader
  handles simple PDFs only.

## Design notes

- **Default embedder** (`embeddings.py`) is a deterministic hashed n-gram
  embedder: word unigrams + bigrams + character trigrams, feature-hashed into a
  512-dim signed vector (blake2b, so results are identical across machines and
  runs), sublinear TF weighting, L2 norm. It is a sparse retriever packed into
  a dense array — strong for keyword-ish questions, serviceable for light
  paraphrase, and it needs no model files whatsoever.
- **Vector store** (`vectorstore.py`) is ~200 lines of numpy with an
  `add / search / delete_source / diverse_top_k` interface, persisted as
  `.npz` + JSONL. Swapping in Chroma, Qdrant, LanceDB, or pgvector later is
  straightforward: reimplement that interface and keep everything else.
- **Memory** (`memory.py`) is an append-only JSONL log of every turn plus a
  user-controlled preferences dict; a compact rendering of both is folded into
  each prompt, so the assistant remembers context across sessions.
- **Graceful degradation** is the core design rule: no Ollama → extractive
  answers with citations; no sentence-transformers → hashed embedder; no
  youtube-transcript-api → clear install message; no pyttsx3 → script only.
- **Privacy**: nothing leaves your machine except the URLs and YouTube videos
  you explicitly ask it to fetch.

## What the full-size version would add

Honest list of the gap between this and a production research companion:

- Neural embeddings by default plus a cross-encoder **reranker**; hybrid
  BM25 + dense retrieval with query rewriting and multi-hop lookups.
- **ANN indexing** (FAISS/HNSW) and incremental updates for 100k+ chunks —
  the current store is exact brute-force cosine, which is fine into the tens
  of thousands.
- Layout-aware **PDF parsing and OCR** for scans, tables, and figures; audio
  and video ingestion via local speech-to-text (e.g., a local Whisper model).
- **Smarter memory**: periodic summarization, entity/topic profiles, and decay
  instead of a raw transcript window.
- **Answer verification**: claim-by-claim grounding checks against sources
  before showing an answer, and refusal calibration.
- **Podcast quality**: multi-speaker neural TTS with pacing, overlaps, and
  music beds, rather than template dialogue + system TTS voices.
- A **web UI**, multi-notebook workspaces, source deduplication, and an
  evaluation harness for retrieval and answer quality.

## License

MIT. Use it, break it, rebuild it.
