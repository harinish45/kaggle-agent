"""Immutable configuration models (loaded externally in L7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class ModelSpec:
    """Context window and output reserve for a single model ID."""

    model_id: str
    context_window: int
    output_reserve: int


@dataclass(frozen=True)
class TokenGuardConfig:
    """Token-budget safety parameters."""

    safety_margin_ratio: float = 0.08
    default_output_reserve: int = 4096
    default_context_window: int = 128000
    chars_per_token: float = 3.2
    max_tool_output_chars: int = 1200


@dataclass(frozen=True)
class EvolutionConfig:
    """Self-improvement promotion/demotion thresholds."""

    min_promotion_runs: int = 5
    promotion_min_success_rate: float = 0.65
    demotion_max_success_rate: float = 0.30
    ema_alpha: float = 0.35
    max_lessons_per_prompt: int = 6
    max_few_shots_per_prompt: int = 4


@dataclass(frozen=True)
class AgentConfig:
    """Validated root configuration object passed inward from L7."""

    default_model: str = "claude-sonnet-4"
    db_path: str = ".kaggle-agent/memory.sqlite3"
    audit_path: str = ".kaggle-agent/audit.jsonl"
    max_code_iterations: int = 4
    max_session_tokens: int = 250000
    tokenguard: TokenGuardConfig = field(default_factory=TokenGuardConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    models: Mapping[str, ModelSpec] = field(default_factory=dict)

    def resolve_model(self, model_id: str | None) -> ModelSpec:
        """Return configured ModelSpec or safe default without hardcoding vendor limits in logic."""
        target = model_id or self.default_model
        if target in self.models:
            return self.models[target]
        return ModelSpec(
            model_id=target,
            context_window=self.tokenguard.default_context_window,
            output_reserve=self.tokenguard.default_output_reserve,
        )
