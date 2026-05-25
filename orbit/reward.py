"""Reward construction Y_t and component metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RewardWeights:
    alpha_r: float = 0.35
    alpha_a: float = 0.20
    alpha_e: float = 0.15
    alpha_c: float = 0.10
    alpha_l: float = 0.10
    alpha_p: float = 0.05
    alpha_s: float = 0.05


@dataclass
class InteractionMetrics:
    explicit_feedback: float = 0.5
    accepted_without_edit: bool = True
    edited_tokens: int = 0
    response_length: int = 1
    clarification_feedback: float = 0.0
    latency_seconds: float = 1.0
    token_cost: float = 0.0
    tool_execution_cost: float = 0.0
    external_api_cost: float = 0.0
    safety_risk: float = 0.0

    @property
    def acceptance(self) -> float:
        return 1.0 if self.accepted_without_edit else 0.0

    @property
    def correction_cost(self) -> float:
        return min(self.edited_tokens / max(self.response_length, 1), 1.0)

    @property
    def latency_penalty(self) -> float:
        return math.log(1 + max(self.latency_seconds, 0.0))

    @property
    def resource_overhead(self) -> float:
        return self.token_cost + self.tool_execution_cost + self.external_api_cost


def compute_reward(metrics: InteractionMetrics, weights: RewardWeights | None = None) -> dict:
    w = weights or RewardWeights()
    y = (
        w.alpha_r * metrics.explicit_feedback
        + w.alpha_a * metrics.acceptance
        - w.alpha_e * metrics.correction_cost
        + w.alpha_c * metrics.clarification_feedback
        - w.alpha_l * metrics.latency_penalty
        - w.alpha_p * metrics.resource_overhead
        - w.alpha_s * metrics.safety_risk
    )
    return {
        "reward": y,
        "components": {
            "explicit_feedback": metrics.explicit_feedback,
            "acceptance": metrics.acceptance,
            "correction_cost": metrics.correction_cost,
            "clarification_feedback": metrics.clarification_feedback,
            "latency_penalty": metrics.latency_penalty,
            "resource_overhead": metrics.resource_overhead,
            "safety_risk": metrics.safety_risk,
        },
        "weights": w.__dict__,
    }
