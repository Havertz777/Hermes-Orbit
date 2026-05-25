"""Feature map psi(C, A) for linear orchestration utility."""

from __future__ import annotations

from .types import Context, OrchestrationAction

FEATURE_NAMES: list[str] = [
    # Context features
    "ambiguity",
    "risk_level",
    "needs_external_info",
    "tool_complexity",
    "execution_required",
    # Action features
    "uses_web",
    "uses_memory",
    "uses_clarify",
    "uses_confirmation",
    "uses_multi_tool",
    # Interaction features
    "ambiguity_x_clarify",
    "risk_x_confirmation",
    "external_x_web",
    "complexity_x_multi_tool",
    "execution_x_confirmation",
    # Operational proxies (estimated from action)
    "predicted_latency",
    "api_cost",
    "interruption_burden",
]


def feature_map(context: Context, action: OrchestrationAction) -> list[float]:
    """Build phi(C, A) as described in the agent pipeline."""
    uses_web = 1.0 if action.tool_mode == "web" else 0.0
    uses_memory = 0.0 if action.memory_mode == "none" else 1.0
    uses_clarify = 1.0 if action.behavior_mode == "clarify" else 0.0
    uses_confirmation = 1.0 if action.behavior_mode == "confirm" else 0.0
    uses_multi_tool = 1.0 if action.tool_mode not in {"none", "web"} else 0.0

    predicted_latency = _latency_proxy(action)
    api_cost = _cost_proxy(action)
    interruption_burden = uses_clarify + uses_confirmation * 0.5

    return [
        context.ambiguity,
        context.risk_level,
        float(context.needs_external_info),
        context.tool_complexity,
        float(context.execution_required),
        uses_web,
        uses_memory,
        uses_clarify,
        uses_confirmation,
        uses_multi_tool,
        context.ambiguity * uses_clarify,
        context.risk_level * uses_confirmation,
        float(context.needs_external_info) * uses_web,
        context.tool_complexity * uses_multi_tool,
        float(context.execution_required) * uses_confirmation,
        predicted_latency,
        api_cost,
        interruption_burden,
    ]


def _latency_proxy(action: OrchestrationAction) -> float:
    score = 0.1
    if action.tool_mode == "web":
        score += 0.3
    if action.tool_mode == "browser":
        score += 0.5
    if action.memory_mode in {"semantic", "hybrid"}:
        score += 0.2
    return min(score, 1.0)


def _cost_proxy(action: OrchestrationAction) -> float:
    score = 0.05
    if action.tool_mode != "none":
        score += 0.25
    if action.memory_mode in {"semantic", "hybrid"}:
        score += 0.15
    return min(score, 1.0)
