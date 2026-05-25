"""Initialize user theta from onboarding questionnaire."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bayesian import BayesianPreferenceModel
from .feature_map import FEATURE_NAMES


def load_questionnaire(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def theta_from_questionnaire(questionnaire: dict) -> BayesianPreferenceModel:
    """Map Likert-style preferences to an initial posterior mean."""
    model = BayesianPreferenceModel()
    mu = np.zeros(model.dim, dtype=float)

    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}

    def bump(feature: str, amount: float) -> None:
        if feature in idx:
            mu[idx[feature]] += amount

    prefs = questionnaire.get("preferences", questionnaire)
    bump("uses_clarify", 0.3 * prefs.get("clarification_tolerance", 0.5))
    bump("uses_confirmation", 0.4 * prefs.get("risk_aversion", 0.5))
    bump("uses_web", 0.3 * prefs.get("fresh_info_preference", 0.5))
    bump("uses_memory", 0.3 * prefs.get("memory_reliance", 0.5))
    bump("interruption_burden", -0.2 * prefs.get("speed_priority", 0.5))
    bump("api_cost", -0.2 * prefs.get("cost_sensitivity", 0.5))
    bump("predicted_latency", -0.2 * prefs.get("speed_priority", 0.5))

    model.mu = mu
    model.precision = np.eye(model.dim) * 2.0
    return model
