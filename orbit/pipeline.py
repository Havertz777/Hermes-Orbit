"""End-to-end ORBIT + Agent pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .behavior_policy import BehaviorPolicy
from .context_extractor import ContextExtractor
from .memory_manager import MemoryManager
from .orbit_controller import OrbitController
from .preferences import load_questionnaire, theta_from_questionnaire
from .prompt_builder import build_prompt
from .reward import InteractionMetrics, compute_reward
from .tool_router import ToolRouter
from .types import PipelineResult


class OrbitPipeline:
    def __init__(
        self,
        *,
        state_dir: Path | None = None,
        questionnaire_path: Path | None = None,
    ) -> None:
        self.state_dir = state_dir or Path.home() / ".hermes" / "orbit-state"
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.extractor = ContextExtractor()
        self.controller = OrbitController()
        self.memory = MemoryManager(preference_store=self.state_dir / "preferences.json")
        self.tools = ToolRouter()
        self.behavior = BehaviorPolicy()

        theta_path = self.state_dir / "theta.json"
        if theta_path.exists():
            from .bayesian import BayesianPreferenceModel

            self.controller.model = BayesianPreferenceModel.load(theta_path)
        elif questionnaire_path and questionnaire_path.exists():
            q = load_questionnaire(questionnaire_path)
            self.controller.model = theta_from_questionnaire(q)
            self.controller.model.save(theta_path)

    def run(
        self,
        query: str,
        history: list[dict[str, Any]] | None = None,
    ) -> PipelineResult:
        history = history or []
        self.memory.history = history

        context = self.extractor.extract(query, history)
        action, score, phi, theta = self.controller.sample_action(context)

        memory_context = self.memory.retrieve(query, action.memory_mode)
        tool_result = self.tools.execute(query, action.tool_mode)
        context_summary = (
            f"task={context.task_type}; risk={context.risk_level:.2f}; ambiguity={context.ambiguity:.2f}; "
            f"external={context.needs_external_info}; execution={context.execution_required}; "
            f"tool_complexity={context.tool_complexity:.2f}"
        )
        behavior_prompt = self.behavior.apply(action.behavior_mode, context_summary=context_summary)

        orchestration_summary = (
            f"task_type={context.task_type}; "
            f"risk={context.risk_level:.2f}; ambiguity={context.ambiguity:.2f}; "
            f"external={context.needs_external_info}; execution={context.execution_required}; "
            f"memory={action.memory_mode}; tool={action.tool_mode}; "
            f"behavior={action.behavior_mode}; score={score:.3f}"
        )

        prompt = build_prompt(
            query=query,
            memory_context=memory_context,
            tool_result=tool_result,
            behavior_prompt=behavior_prompt,
            orchestration_summary=orchestration_summary,
        )

        metadata = {
            "theta_sample": theta.tolist(),
            "context_summary": context_summary,
            "orchestration_summary": orchestration_summary,
        }

        return PipelineResult(
            context=context,
            action=action,
            feature_vector=phi,
            score=score,
            memory_context=memory_context,
            tool_result=tool_result,
            behavior_prompt=behavior_prompt,
            prompt=prompt,
            metadata=metadata,
        )

    def record_feedback(
        self,
        phi: list[float],
        metrics: InteractionMetrics,
    ) -> dict:
        reward_info = compute_reward(metrics)
        self.controller.model.update(phi, reward_info["reward"])
        self.controller.model.save(self.state_dir / "theta.json")
        return reward_info

    def format_hermes_context(self, result: PipelineResult) -> str:
        return (
            "ORBIT Personalized Orchestration (auto-selected for this turn):\n"
            f"- Context: {result.context.to_dict()}\n"
            f"- Action (M,T,B): {result.action.to_dict()}\n"
            f"- Utility score: {result.score:.3f}\n\n"
            f"{result.behavior_prompt}\n\n"
            "Suggested working prompt:\n"
            f"{result.prompt}"
        )
