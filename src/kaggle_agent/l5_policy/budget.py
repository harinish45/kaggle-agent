"""Deterministic TokenGuard budget calculation (zero I/O)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from kaggle_agent.l4_model.config import ModelSpec, TokenGuardConfig


@dataclass(frozen=True)
class BudgetPlan:
    """Computed token budget with explicit output reserve and rounded-up safety margin."""

    model_id: str
    context_window: int
    output_reserve: int
    safety_margin: int
    input_budget: int
    session_remaining: int
    effective_input_budget: int


def compute_budget_plan(
    model: ModelSpec,
    guard_cfg: TokenGuardConfig,
    session_remaining: int,
) -> BudgetPlan:
    """Compute deterministic input_budget = context_window - output_reserve - ceil(margin)."""
    if model.context_window <= 0:
        raise ValueError("context_window must be positive")
    if model.output_reserve <= 0:
        raise ValueError("output_reserve must be strictly positive")
    if not (0.05 <= guard_cfg.safety_margin_ratio <= 0.30):
        raise ValueError("safety_margin_ratio must be within [0.05, 0.30]")

    safety_margin = int(math.ceil(model.context_window * guard_cfg.safety_margin_ratio))
    input_budget = model.context_window - model.output_reserve - safety_margin
    if input_budget <= 0:
        raise ValueError(
            f"Invalid budget for {model.model_id}: input_budget={input_budget} <= 0"
        )

    bounded_remaining = max(0, session_remaining)
    effective_input_budget = min(input_budget, bounded_remaining)
    return BudgetPlan(
        model_id=model.model_id,
        context_window=model.context_window,
        output_reserve=model.output_reserve,
        safety_margin=safety_margin,
        input_budget=input_budget,
        session_remaining=bounded_remaining,
        effective_input_budget=effective_input_budget,
    )
