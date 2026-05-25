"""Tool routing stage (ToolRouter)."""

from __future__ import annotations


class ToolRouter:
    """Route external tool calls based on selected tool mode."""

    def execute(self, query: str, mode: str) -> str | None:
        if mode == "none":
            return None
        if mode == "web":
            return self._web_search_stub(query)
        if mode == "code":
            return (
                "Use Hermes built-in terminal / code tools for implementation. "
                f"Task: {query}"
            )
        if mode == "browser":
            return (
                "Use Hermes browser tools if available. "
                f"Navigation target derived from: {query}"
            )
        if mode == "file":
            return (
                "Use Hermes file tools (read_file, write_file) for document tasks. "
                f"Task: {query}"
            )
        return None

    @staticmethod
    def _web_search_stub(query: str) -> str:
        return (
            "[ORBIT tool hint] This task likely needs fresh external information. "
            f"Consider web_search / web_extract for: {query}"
        )
