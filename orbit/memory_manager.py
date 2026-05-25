"""Memory retrieval stage (MemoryManager)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MemoryManager:
    def __init__(
        self,
        *,
        history: list[dict[str, Any]] | None = None,
        vector_db: Any | None = None,
        preference_store: Path | None = None,
    ) -> None:
        self.history = history or []
        self.vector_db = vector_db
        self.preference_store = preference_store

    def retrieve(self, query: str, mode: str) -> list[str]:
        if mode == "none":
            return []
        if mode == "recent":
            return [self._format_turn(t) for t in self.history[-5:]]
        if mode == "semantic":
            if self.vector_db is not None and hasattr(self.vector_db, "search"):
                hits = self.vector_db.search(query)
                return [str(h) for h in hits]
            return self._keyword_fallback(query)
        if mode == "preference":
            return self._load_preferences()
        if mode == "hybrid":
            chunks: list[str] = []
            chunks.extend(self.retrieve(query, "recent"))
            chunks.extend(self.retrieve(query, "semantic"))
            chunks.extend(self.retrieve(query, "preference"))
            return list(dict.fromkeys(chunks))
        return []

    def _keyword_fallback(self, query: str) -> list[str]:
        tokens = {t.lower() for t in query.split() if len(t) > 2}
        results: list[str] = []
        for turn in self.history:
            text = self._format_turn(turn).lower()
            if tokens & set(text.split()):
                results.append(self._format_turn(turn))
        return results[-3:]

    def _load_preferences(self) -> list[str]:
        if not self.preference_store or not self.preference_store.exists():
            return []
        try:
            data = json.loads(self.preference_store.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        prefs = data.get("preferences", data)
        if isinstance(prefs, dict):
            return [f"{k}: {v}" for k, v in prefs.items()]
        if isinstance(prefs, list):
            return [str(p) for p in prefs]
        return []

    @staticmethod
    def _format_turn(turn: dict[str, Any]) -> str:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        return f"{role}: {content}"
