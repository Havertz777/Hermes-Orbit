"""ORBIT controller: Thompson sampling over safe orchestration actions."""

from __future__ import annotations

import numpy as np

from .actions import enumerate_safe_actions
from .bayesian import BayesianPreferenceModel
from .feature_map import feature_map
from .types import Context, OrchestrationAction


class OrbitController:
    def __init__(self, model: BayesianPreferenceModel | None = None) -> None:
        self.model = model or BayesianPreferenceModel()

    def sample_action(
        self,
        context: Context,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[OrchestrationAction, float, list[float], np.ndarray]:
        theta = self.model.sample_theta(rng=rng)
        actions = enumerate_safe_actions(context)

        best_score = -1e9
        best_action: OrchestrationAction | None = None
        best_phi: list[float] = []

        for action in actions:
            phi = feature_map(context, action)
            score = float(np.dot(theta, phi))
            score += self._action_prior(context, action)
            if score > best_score:
                best_score = score
                best_action = action
                best_phi = phi

        assert best_action is not None
        return best_action, best_score, best_phi, theta

    @staticmethod
    def _action_prior(context: Context, action: OrchestrationAction) -> float:
        bonus = 0.0
        if context.needs_external_info and action.tool_mode in {"web", "browser"}:
            bonus += 0.15
        if context.execution_required and action.behavior_mode == "confirm":
            bonus += 0.2
        if context.ambiguity >= 0.5 and action.behavior_mode == "clarify":
            bonus += 0.1
        if context.risk_level < 0.35 and action.behavior_mode == "direct":
            bonus += 0.08
        if context.task_type == "coding" and action.tool_mode in {"code", "file"}:
            bonus += 0.12
        return bonus
