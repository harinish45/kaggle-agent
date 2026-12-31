"""Pure self-improvement scoring, EMA updates, and promotion/demotion policy."""

from __future__ import annotations

from kaggle_agent.l4_model.config import EvolutionConfig
from kaggle_agent.l4_model.memory import Episode, Outcome, StrategyStats, StrategyStatus


def compute_episode_efficiency(episode: Episode) -> float:
    """Score efficiency: reward cheap wins, penalize EXPENSIVE failures (fixes S1 inversion)."""
    token_k = max(episode.tokens_used / 1000.0, 0.1)
    retry_penalty = 1.0 / max(episode.iterations_to_pass, 1)
    gain = episode.metric_gain()

    if episode.outcome == Outcome.IMPROVED:
        base = 1.0 + min(max(gain * 100.0, 0.0), 50.0)
        return round((base * retry_penalty) / token_k, 6)
    if episode.outcome == Outcome.SUCCEEDED:
        # Neutral-positive: ran cleanly without metric regression.
        return round((0.25 * retry_penalty) / token_k, 6)
    if episode.outcome == Outcome.REGRESSED:
        # Penalize token waste proportionally instead of dividing by token_k.
        return round(-(0.5 + 0.1 * token_k), 6)
    # FAILED: expensive failures score strictly worse than cheap failures.
    return round(-(1.0 + 0.2 * token_k), 6)


def classify_strategy_status(
    runs: int,
    improvement_rate: float,
    success_rate: float,
    ema_efficiency: float,
    cfg: EvolutionConfig,
) -> StrategyStatus:
    """Promote only after verified metric improvements; demote repeated losers."""
    if runs < cfg.min_promotion_runs:
        return StrategyStatus.CANDIDATE
    if improvement_rate >= cfg.promotion_min_success_rate and ema_efficiency > 0.0:
        return StrategyStatus.PROMOTED
    if success_rate <= cfg.demotion_max_success_rate or ema_efficiency < 0.0:
        return StrategyStatus.DEMOTED
    return StrategyStatus.CANDIDATE


def update_strategy_stats(
    existing: StrategyStats | None,
    episode: Episode,
    cfg: EvolutionConfig,
    now_iso: str,
) -> StrategyStats:
    """Purely update rolling EMA efficiency stats from a new episode."""
    eff = compute_episode_efficiency(episode)
    alpha = cfg.ema_alpha
    is_success = 1 if episode.outcome == Outcome.SUCCEEDED else 0
    is_improved = 1 if episode.outcome == Outcome.IMPROVED else 0
    is_failed = 1 if episode.outcome in (Outcome.FAILED, Outcome.REGRESSED) else 0

    if existing is None:
        runs = 1
        successes = is_success
        improvements = is_improved
        failures = is_failed
        ema_eff = eff
        avg_tokens = float(episode.tokens_used)
        avg_iters = float(max(episode.iterations_to_pass, 1))
    else:
        runs = existing.runs + 1
        successes = existing.successes + is_success
        improvements = existing.improvements + is_improved
        failures = existing.failures + is_failed
        ema_eff = round((1.0 - alpha) * existing.ema_efficiency + alpha * eff, 6)
        avg_tokens = round(
            (existing.avg_tokens * existing.runs + episode.tokens_used) / runs, 2
        )
        avg_iters = round(
            (existing.avg_iterations * existing.runs + max(episode.iterations_to_pass, 1)) / runs,
            2,
        )

    success_rate = (successes + improvements) / runs
    improvement_rate = improvements / runs
    status = classify_strategy_status(runs, improvement_rate, success_rate, ema_eff, cfg)
    return StrategyStats(
        task_type=episode.task_type,
        strategy_name=episode.strategy_name,
        runs=runs,
        successes=successes,
        improvements=improvements,
        failures=failures,
        ema_efficiency=ema_eff,
        avg_tokens=avg_tokens,
        avg_iterations=avg_iters,
        status=status,
        updated_at=now_iso,
    )
