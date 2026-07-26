"""Persistent memory: every conversation turn + user preferences.

Layout (data/memory/):
    conversations.jsonl  append-only log; one JSON object per turn
    preferences.json     a small key/value dict the user controls

The chat layer folds a compact rendering of both into every prompt, so
the assistant remembers who you are and what was recently discussed -
across sessions, entirely on local disk.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import config


class Memory:
    def __init__(self, directory: Optional[Path] = None):
        self.dir = Path(directory or config.MEMORY_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.conversations_path = self.dir / "conversations.jsonl"
        self.preferences_path = self.dir / "preferences.json"

    # ------------------------------------------------------------------
    # conversation log
    # ------------------------------------------------------------------
    def log_turn(
        self,
        role: str,
        content: str,
        citations: Optional[List[str]] = None,
        session: Optional[str] = None,
    ) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": session,
            "role": role,
            "content": content,
        }
        if citations:
            record["citations"] = citations
        with self.conversations_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def turns(self) -> List[dict]:
        if not self.conversations_path.exists():
            return []
        out: List[dict] = []
        for line in self.conversations_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # never let one bad line break memory
        return out

    def recent_turns(self, n: int = 6) -> List[dict]:
        return self.turns()[-n:]

    def clear_history(self) -> int:
        count = len(self.turns())
        if self.conversations_path.exists():
            # truncate rather than unlink: works even on delete-restricted mounts
            self.conversations_path.write_text("", encoding="utf-8")
        return count

    # ------------------------------------------------------------------
    # preferences
    # ------------------------------------------------------------------
    @property
    def preferences(self) -> Dict[str, str]:
        if not self.preferences_path.exists():
            return {}
        try:
            data = json.loads(self.preferences_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def set_preference(self, key: str, value: Optional[str]) -> Dict[str, str]:
        prefs = self.preferences
        if value is None:
            prefs.pop(key, None)
        else:
            prefs[key] = value
        self.preferences_path.write_text(
            json.dumps(prefs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return prefs

    # ------------------------------------------------------------------
    # prompt context
    # ------------------------------------------------------------------
    def context_block(self, max_turns: int = 6, max_chars_per_turn: int = 280) -> str:
        """Compact memory rendering that gets folded into each chat prompt."""
        parts: List[str] = []
        prefs = self.preferences
        if prefs:
            rendered = "; ".join(f"{k}: {v}" for k, v in sorted(prefs.items()))
            parts.append(f"User preferences (respect these): {rendered}")
        recent = self.recent_turns(max_turns)
        if recent:
            lines = []
            for turn in recent:
                content = " ".join(str(turn.get("content", "")).split())
                if len(content) > max_chars_per_turn:
                    content = content[: max_chars_per_turn - 3] + "..."
                lines.append(f"  {turn.get('role', '?')}: {content}")
            parts.append(
                "Recent conversation (may be from earlier sessions):\n"
                + "\n".join(lines)
            )
        return "\n".join(parts)

    def stats(self) -> dict:
        turns = self.turns()
        return {
            "turns": len(turns),
            "sessions": len({t.get("session") for t in turns if t.get("session")}),
            "preferences": len(self.preferences),
            "path": str(self.dir),
        }
