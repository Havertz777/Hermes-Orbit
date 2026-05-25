"""Bayesian linear preference model with Thompson sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .feature_map import FEATURE_NAMES


class BayesianPreferenceModel:
    """Maintains posterior over orchestration weight vector w (theta)."""

    def __init__(
        self,
        dim: int | None = None,
        *,
        prior_mean: float = 0.0,
        prior_var: float = 1.0,
        noise_var: float = 0.25,
        max_precision: float = 1e6,
    ) -> None:
        self.dim = dim or len(FEATURE_NAMES)
        self.noise_var = noise_var
        self.max_precision = max_precision
        self.mu = np.full(self.dim, prior_mean, dtype=float)
        self.precision = np.eye(self.dim, dtype=float) / prior_var

    def sample_theta(self, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        cov = np.linalg.inv(self.precision + np.eye(self.dim) * 1e-9)
        return rng.multivariate_normal(self.mu, cov)

    def score(self, phi: list[float], theta: np.ndarray | None = None) -> float:
        vec = np.asarray(phi, dtype=float)
        w = theta if theta is not None else self.mu
        return float(np.dot(w, vec))

    def update(self, phi: list[float], reward: float) -> None:
        x = np.asarray(phi, dtype=float).reshape(-1, 1)
        precision = self.precision + (x @ x.T) / self.noise_var
        precision = np.clip(precision, -self.max_precision, self.max_precision)
        self.mu = np.linalg.solve(
            precision,
            self.precision @ self.mu + (x.flatten() * reward) / self.noise_var,
        )
        self.precision = precision

    def to_dict(self) -> dict:
        return {
            "dim": self.dim,
            "mu": self.mu.tolist(),
            "precision": self.precision.tolist(),
            "noise_var": self.noise_var,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BayesianPreferenceModel":
        model = cls(dim=data["dim"], noise_var=data.get("noise_var", 0.25))
        model.mu = np.asarray(data["mu"], dtype=float)
        model.precision = np.asarray(data["precision"], dtype=float)
        return model

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BayesianPreferenceModel":
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
