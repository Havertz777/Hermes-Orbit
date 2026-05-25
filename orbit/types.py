"""Shared types for the ORBIT personalized agent pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Context:
    task_type: str
    risk_level: float
    ambiguity: float
    needs_external_info: bool
    execution_required: bool
    tool_complexity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "risk_level": self.risk_level,
            "ambiguity": self.ambiguity,
            "needs_external_info": self.needs_external_info,
            "execution_required": self.execution_required,
            "tool_complexity": self.tool_complexity,
        }


@dataclass
class OrchestrationAction:
    """Orchestration triplet A = (M, T, B)."""

    memory_mode: str
    tool_mode: str
    behavior_mode: str

    def to_dict(self) -> dict[str, str]:
        return {
            "memory_mode": self.memory_mode,
            "tool_mode": self.tool_mode,
            "behavior_mode": self.behavior_mode,
        }


@dataclass
class PipelineResult:
    context: Context
    action: OrchestrationAction
    feature_vector: list[float]
    score: float
    memory_context: list[str] = field(default_factory=list)
    tool_result: str | None = None
    behavior_prompt: str = ""
    prompt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": self.context.to_dict(),
            "action": self.action.to_dict(),
            "feature_vector": self.feature_vector,
            "score": self.score,
            "memory_context": self.memory_context,
            "tool_result": self.tool_result,
            "behavior_prompt": self.behavior_prompt,
            "prompt": self.prompt,
            "metadata": self.metadata,
        }
