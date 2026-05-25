"""Behavior policy stage (BehaviorPolicy)."""

from __future__ import annotations


class BehaviorPolicy:
    def apply(self, behavior_mode: str, context_summary: str = "") -> str:
        if behavior_mode == "direct":
            return (
                "Answer immediately with a concrete result.\n"
                "Do not ask for confirmation unless the request is unsafe.\n"
                f"Context: {context_summary}"
            )
        if behavior_mode == "clarify":
            return (
                "Ask one or two targeted clarification questions only for the missing information that blocks progress.\n"
                "Do not over-clarify if the answer can be reasonably inferred.\n"
                f"Context: {context_summary}"
            )
        if behavior_mode == "confirm":
            return (
                "Explain the intended action briefly and require explicit user confirmation before execution or irreversible changes.\n"
                f"Context: {context_summary}"
            )
        return f"Follow default safe assistant behavior. Context: {context_summary}"
