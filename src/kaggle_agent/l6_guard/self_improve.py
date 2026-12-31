"""Self-improving orchestration loop: record -> reflect -> evolve -> retrieve."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Optional

from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import Clock, SystemClock
from kaggle_agent.l3_strategy.planner import PlannedTask, build_plan
from kaggle_agent.l3_strategy.reflection import categorize_error, extract_lesson_rule
from kaggle_agent.l3_strategy.retrieval import rank_bm25
from kaggle_agent.l4_model.config import AgentConfig
from kaggle_agent.l4_model.memory import (
    Episode,
    ErrorCategory,
    Lesson,
    MetricDirection,
    Outcome,
    StrategyStats,
    StrategyStatus,
)


@dataclass(frozen=True)
class RecordOutcomeResult:
    """Result of recording an episode and updating self-improvement state."""

    episode: Episode
    lesson: Lesson
    strategy_stats: StrategyStats

    def to_dict(self) -> dict:
        return {
            "episodeId": self.episode.episode_id,
            "outcome": self.episode.outcome.value,
            "metricGain": round(self.episode.metric_gain(), 6),
            "errorCategory": self.episode.error_category.value,
            "lesson": {
                "lessonId": self.lesson.lesson_id,
                "rule": self.lesson.rule_text,
                "confidence": self.lesson.confidence,
                "evidenceCount": self.lesson.evidence_count,
                "status": self.lesson.status.value,
            },
            "strategy": {
                "taskType": self.strategy_stats.task_type,
                "strategyName": self.strategy_stats.strategy_name,
                "runs": self.strategy_stats.runs,
                "successRate": round(self.strategy_stats.success_rate(), 4),
                "emaEfficiency": self.strategy_stats.ema_efficiency,
                "avgTokens": self.strategy_stats.avg_tokens,
                "status": self.strategy_stats.status.value,
            },
        }


class SelfImprovementEngine:
    """Compounds agent efficiency across Kaggle runs using local SQLite + BM25."""

    def __init__(
        self,
        config: AgentConfig,
        store: MemoryStore,
        clock: Clock | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._clock = clock or SystemClock()
        self._audit = audit

    def record_episode(
        self,
        *,
        competition: str,
        task_type: str,
        strategy_name: str,
        task_description: str,
        code_summary: str,
        metric_name: str,
        metric_direction: MetricDirection,
        outcome: Outcome,
        tokens_used: int,
        iterations_to_pass: int = 1,
        metric_before: Optional[float] = None,
        metric_after: Optional[float] = None,
        error_message: str = "",
        session_id: str = "default",
    ) -> RecordOutcomeResult:
        """Persist episode, extract/update lesson, and recompute EMA strategy stats."""
        now_iso = self._clock.now_iso()
        code_hash = hashlib.sha256(code_summary.encode("utf-8")).hexdigest()[:16]
        seq = len(self._store.list_episodes(limit=100000)) + 1
        ep_seed = f"{seq}:{now_iso}:{competition}:{task_type}:{strategy_name}:{code_hash}"
        episode_id = f"ep_{hashlib.sha256(ep_seed.encode('utf-8')).hexdigest()[:12]}"

        error_cat = categorize_error(error_message) if error_message else ErrorCategory.NONE
        episode = Episode(
            episode_id=episode_id,
            competition=competition,
            task_type=task_type,
            strategy_name=strategy_name,
            task_description=task_description,
            code_summary=code_summary,
            code_hash=code_hash,
            metric_name=metric_name,
            metric_direction=metric_direction,
            metric_before=metric_before,
            metric_after=metric_after,
            tokens_used=max(0, int(tokens_used)),
            iterations_to_pass=max(1, int(iterations_to_pass)),
            outcome=outcome,
            error_category=error_cat,
            error_message=error_message[:500],
            created_at=now_iso,
        )
        self._store.save_episode(episode)

        # Update rolling EMA strategy stats.
        from kaggle_agent.l5_policy.evolution import update_strategy_stats

        existing_stats = self._store.get_strategy_stats(task_type, strategy_name)
        updated_stats = update_strategy_stats(
            existing_stats, episode, self._config.evolution, now_iso
        )
        self._store.upsert_strategy_stats(updated_stats)

        # Derive or reinforce durable lesson.
        lesson_key = f"{task_type}:{strategy_name}:{error_cat.value}"
        lesson_id = f"ls_{hashlib.sha256(lesson_key.encode('utf-8')).hexdigest()[:12]}"
        prev_lesson = self._store.get_lesson(lesson_id)
        is_pos = outcome in (Outcome.IMPROVED, Outcome.SUCCEEDED)
        pos_count = (prev_lesson.positive_count if prev_lesson else 0) + (1 if is_pos else 0)
        neg_count = (prev_lesson.negative_count if prev_lesson else 0) + (0 if is_pos else 1)
        evidence = pos_count + neg_count
        # Laplace-smoothed confidence in [0.1, 0.99].
        confidence = round(min(0.99, max(0.10, (pos_count + 1.0) / (evidence + 2.0))), 4)
        rule_text = extract_lesson_rule(episode)
        status = updated_stats.status if evidence >= self._config.evolution.min_promotion_runs else StrategyStatus.CANDIDATE

        lesson = Lesson(
            lesson_id=lesson_id,
            scope="global",
            task_type=task_type,
            error_category=error_cat,
            strategy_name=strategy_name,
            rule_text=rule_text,
            confidence=confidence,
            evidence_count=evidence,
            positive_count=pos_count,
            negative_count=neg_count,
            status=status,
            updated_at=now_iso,
        )
        self._store.upsert_lesson(lesson)

        if self._audit is not None:
            self._audit.emit(
                event_type="episode_recorded",
                session_id=session_id,
                details={
                    "episode_id": episode.episode_id,
                    "task_type": task_type,
                    "strategy_name": strategy_name,
                    "outcome": outcome.value,
                    "tokens_used": episode.tokens_used,
                    "strategy_status": updated_stats.status.value,
                },
            )
        return RecordOutcomeResult(episode=episode, lesson=lesson, strategy_stats=updated_stats)

    def retrieve_context(
        self,
        query: str,
        task_type: Optional[str] = None,
    ) -> dict:
        """Retrieve top BM25 lessons and few-shot episodes boosted by verified efficiency."""
        all_lessons = self._store.list_lessons(task_type=task_type, limit=200)
        all_episodes = self._store.list_episodes(task_type=task_type, limit=200)
        stats_map = {
            (s.task_type, s.strategy_name): s
            for s in self._store.list_strategy_stats(task_type=task_type)
        }

        def lesson_boost(ls: Lesson) -> float:
            status_bonus = 1.5 if ls.status == StrategyStatus.PROMOTED else (-1.0 if ls.status == StrategyStatus.DEMOTED else 0.0)
            return ls.confidence + status_bonus

        def episode_boost(ep: Episode) -> float:
            st = stats_map.get((ep.task_type, ep.strategy_name))
            eff = st.ema_efficiency if st else 0.0
            gain_bonus = 1.0 if ep.outcome == Outcome.IMPROVED else (0.3 if ep.outcome == Outcome.SUCCEEDED else -0.5)
            return gain_bonus + max(-1.0, min(2.0, eff * 0.25))

        top_lessons = rank_bm25(
            query=query,
            items=all_lessons,
            text_fn=lambda l: f"{l.task_type} {l.strategy_name} {l.error_category.value} {l.rule_text}",
            limit=self._config.evolution.max_lessons_per_prompt,
            boost_fn=lesson_boost,
        )
        top_episodes = rank_bm25(
            query=query,
            items=all_episodes,
            text_fn=lambda e: f"{e.task_type} {e.strategy_name} {e.task_description} {e.code_summary}",
            limit=self._config.evolution.max_few_shots_per_prompt,
            boost_fn=episode_boost,
        )
        return {
            "lessons": [
                {
                    "lessonId": l.lesson_id,
                    "taskType": l.task_type,
                    "strategy": l.strategy_name,
                    "status": l.status.value,
                    "confidence": l.confidence,
                    "rule": l.rule_text,
                }
                for l in top_lessons
            ],
            "fewShots": [
                {
                    "episodeId": e.episode_id,
                    "competition": e.competition,
                    "taskType": e.task_type,
                    "strategy": e.strategy_name,
                    "outcome": e.outcome.value,
                    "metricGain": round(e.metric_gain(), 6),
                    "tokensUsed": e.tokens_used,
                    "summary": e.code_summary,
                }
                for e in top_episodes
            ],
        }

    def generate_plan(self, competition: str, metric_name: str) -> List[PlannedTask]:
        """Generate a competition plan guided by promoted/demoted strategy history."""
        stats = self._store.list_strategy_stats()
        lessons = self._store.list_lessons(limit=50)
        return build_plan(competition, metric_name, stats, lessons)

    def evolution_report(self) -> dict:
        """Summarize promoted, candidate, and demoted strategies + efficiency metrics."""
        stats = self._store.list_strategy_stats()
        promoted = [s for s in stats if s.status == StrategyStatus.PROMOTED]
        demoted = [s for s in stats if s.status == StrategyStatus.DEMOTED]
        candidates = [s for s in stats if s.status == StrategyStatus.CANDIDATE]
        return {
            "totalStrategies": len(stats),
            "promotedCount": len(promoted),
            "candidateCount": len(candidates),
            "demotedCount": len(demoted),
            "promoted": [
                {
                    "taskType": s.task_type,
                    "strategy": s.strategy_name,
                    "runs": s.runs,
                    "successRate": round(s.success_rate(), 4),
                    "emaEfficiency": s.ema_efficiency,
                    "avgTokens": s.avg_tokens,
                }
                for s in promoted
            ],
            "demoted": [
                {
                    "taskType": s.task_type,
                    "strategy": s.strategy_name,
                    "runs": s.runs,
                    "successRate": round(s.success_rate(), 4),
                    "emaEfficiency": s.ema_efficiency,
                }
                for s in demoted
            ],
            "candidates": [
                {
                    "taskType": s.task_type,
                    "strategy": s.strategy_name,
                    "runs": s.runs,
                    "successRate": round(s.success_rate(), 4),
                    "emaEfficiency": s.ema_efficiency,
                }
                for s in candidates
            ],
        }
