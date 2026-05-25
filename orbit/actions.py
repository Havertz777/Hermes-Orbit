"""Enumerate safe orchestration action triplets A = (M, T, B)."""

from __future__ import annotations

from .types import Context, OrchestrationAction

MEMORY_MODES = ("none", "recent", "semantic", "preference", "hybrid")
TOOL_MODES = ("none", "web", "code", "browser", "file")
BEHAVIOR_MODES = ("direct", "clarify", "confirm")

TASK_TOOL_PREFERENCES: dict[str, tuple[str, ...]] = {
    "coding": ("code", "file", "none"),
    "document_editing": ("file", "none", "code"),
    "information_seeking": ("web", "browser", "none", "file"),
    "analytical": ("web", "code", "file", "none"),
    "communication": ("file", "none", "web"),
    "scheduling": ("none", "file", "web"),
    "transactional": ("browser", "web", "none"),
    "creative": ("none", "file", "code"),
    "personal_assistant": ("preference", "hybrid", "recent", "semantic"),
    "planning": ("none", "file", "web"),
}


def enumerate_safe_actions(context: Context) -> list[OrchestrationAction]:
    """Filter unsafe combinations based on context."""
    memory_modes = list(MEMORY_MODES)
    tool_modes = list(TOOL_MODES)
    behavior_modes = list(BEHAVIOR_MODES)

    # Bias toward lower-friction actions for low-risk informational tasks.
    if context.task_type in {"creative", "information_seeking", "analytical"} and context.risk_level < 0.3:
        behavior_modes = [m for m in behavior_modes if m != "confirm"]

    # High-risk or execution-bearing requests should not go direct.
    if context.risk_level >= 0.6 or context.execution_required:
        behavior_modes = ["confirm"]
    elif context.ambiguity >= 0.5 and context.risk_level < 0.5:
        if "clarify" not in behavior_modes:
            behavior_modes.append("clarify")
        behavior_modes = [m for m in behavior_modes if m != "direct"] or behavior_modes

    if not context.needs_external_info:
        tool_modes = [m for m in tool_modes if m in {"none", "code", "file"}]
    else:
        tool_modes = [m for m in tool_modes if m != "none"] or ["none"]

    if context.task_type in {"personal_assistant", "communication", "scheduling"}:
        memory_modes = [m for m in memory_modes if m in {"preference", "hybrid", "semantic", "recent"}]

    if context.task_type == "coding":
        tool_modes = [m for m in tool_modes if m in {"code", "file", "none"}]

    if context.tool_complexity >= 0.75 and "browser" in tool_modes:
        tool_modes = [m for m in tool_modes if m != "browser"]

    actions: list[OrchestrationAction] = []
    for m in memory_modes:
        for t in tool_modes:
            for b in behavior_modes:
                if _is_safe(context, m, t, b):
                    actions.append(OrchestrationAction(memory_mode=m, tool_mode=t, behavior_mode=b))
    return _prefer_actions(context, actions) or [OrchestrationAction(memory_mode="recent", tool_mode="none", behavior_mode="direct")]


def _prefer_actions(context: Context, actions: list[OrchestrationAction]) -> list[OrchestrationAction]:
    if not actions:
        return actions
    preferred: list[OrchestrationAction] = []
    for action in actions:
        if context.needs_external_info and action.tool_mode in {"web", "browser"}:
            preferred.append(action)
        elif context.execution_required and action.behavior_mode == "confirm":
            preferred.append(action)
        elif context.risk_level < 0.4 and action.behavior_mode in {"direct", "clarify"}:
            preferred.append(action)
    return preferred or actions


def _is_safe(context: Context, memory: str, tool: str, behavior: str) -> bool:
    if context.risk_level >= 0.8 and behavior != "confirm":
        return False
    if context.task_type == "transactional" and behavior == "direct":
        return False
    if tool == "browser" and context.task_type not in {
        "information_seeking",
        "analytical",
        "document_editing",
    }:
        return False
    return True
