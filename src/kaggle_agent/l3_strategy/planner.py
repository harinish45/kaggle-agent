"""Pure task planner and adaptive replanner (fixes upstream commented-out replanner)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from kaggle_agent.l4_model.memory import Lesson, StrategyStats, StrategyStatus


@dataclass(frozen=True)
class PlannedTask:
    """Single actionable Kaggle workflow task."""

    order: int
    task_type: str
    title: str
    strategy_hint: str
    acceptance_criteria: str

    def to_dict(self) -> dict:
        return {
            "order": self.order,
            "taskType": self.task_type,
            "title": self.title,
            "strategyHint": self.strategy_hint,
            "acceptanceCriteria": self.acceptance_criteria,
        }


_DEFAULT_STAGES: tuple[tuple[str, str, str], ...] = (
    ("eda", "Inspect schema, target distribution, missingness, and leakage risks", "Written profile with zero blind assumptions"),
    ("cv_baseline", "Build leak-free CV split and fast baseline model", "Reproducible CV score + valid baseline submission"),
    ("feature_eng", "Engineer domain-specific features with inside-fold fitting", "Positive CV delta over baseline"),
    ("model_diversity", "Train diverse model families (GBDT, linear/kernel, neural/KNN)", "OOF predictions saved with aligned fold IDs"),
    ("ensemble_post", "Blend/stack diverse OOF predictions and align post-processing to metric", "Ensemble beats every single model on CV"),
    ("verify_submit", "Validate submission shape, IDs, NaNs, and distribution sanity", "Submission passes all integrity checks"),
)


def build_plan(
    competition: str,
    metric_name: str,
    stats: Sequence[StrategyStats],
    lessons: Sequence[Lesson],
) -> List[PlannedTask]:
    """Generate a self-improving plan that prioritizes promoted strategies and avoids demoted ones."""
    promoted_by_type: dict[str, StrategyStats] = {}
    demoted_by_type: dict[str, set[str]] = {}
    for st in stats:
        if st.status == StrategyStatus.PROMOTED:
            prev = promoted_by_type.get(st.task_type)
            if prev is None or st.ema_efficiency > prev.ema_efficiency:
                promoted_by_type[st.task_type] = st
        elif st.status == StrategyStatus.DEMOTED:
            demoted_by_type.setdefault(st.task_type, set()).add(st.strategy_name)

    tasks: List[PlannedTask] = []
    for idx, (task_type, title, criteria) in enumerate(_DEFAULT_STAGES, start=1):
        best = promoted_by_type.get(task_type)
        avoided = sorted(demoted_by_type.get(task_type, set()))
        if best is not None:
            hint = f"Prefer promoted strategy '{best.strategy_name}' (EMA eff={best.ema_efficiency:.3f})"
        else:
            hint = f"Run minimal baseline for {task_type} targeting {metric_name}"
        if avoided:
            hint += f"; avoid demoted: {', '.join(avoided)}"
        tasks.append(
            PlannedTask(
                order=idx,
                task_type=task_type,
                title=f"[{competition}] {title}",
                strategy_hint=hint,
                acceptance_criteria=criteria,
            )
        )
    return tasks
