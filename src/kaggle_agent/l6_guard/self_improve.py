"""Self-improving orchestration loop: atomic writes, UUID4 IDs, idempotency, FTS5-backed retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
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
from kaggle_agent.l5_policy.evolution import update_strategy_stats


@dataclass(frozen=True)
class RecordOutcomeResult:
    """Result of recording an episode and updating self-improvement state."""

    episode: Episode
    lesson: Lesson
    strategy_stats: StrategyStats
    deduplicated: bool = False

    def to_dict(self) -> dict:
        return {
            "episodeId": self.episode.episode_id,
            "deduplicated": self.deduplicated,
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


def _lesson_id_json(task_type: str, strategy_name: str, error_cat: str, polarity: str) -> str:
    """Collision-free JSON-encoded lesson ID (4.10)."""
    key = json.dumps([task_type, strategy_name, error_cat, polarity])
    return f"ls_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _lesson_id_legacy(task_type: str, strategy_name: str, error_cat: str, polarity: str) -> str:
    """Pre-v0.5.4 ':'-joined lesson ID kept strictly for backward-compatible lookup (R4/R5)."""
    key = f"{task_type}:{strategy_name}:{error_cat}:{polarity}"
    return f"ls_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _resolve_existing_lesson(
    store: MemoryStore,
    task_type: str,
    strategy_name: str,
    error_cat: ErrorCategory,
    polarity: str,
) -> Optional[Lesson]:
    """Find an existing lesson under the JSON ID, or a matching legacy v0.5.3 ID without risking collisions."""
    existing = store.get_lesson(_lesson_id_json(task_type, strategy_name, error_cat.value, polarity))
    if existing is not None:
        return existing
    legacy = store.get_lesson(_lesson_id_legacy(task_type, strategy_name, error_cat.value, polarity))
    if legacy is not None:
        legacy_pol = "POS" if (legacy.positive_count > 0 or legacy.negative_count == 0) else "NEG"
        if (
            legacy.task_type == task_type
            and legacy.strategy_name == strategy_name
            and legacy.error_category == error_cat
            and legacy_pol == polarity
        ):
            return legacy
    return None


class SelfImprovementEngine:
    """Compounds agent efficiency across Kaggle runs using atomic SQLite + FTS5/BM25."""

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
        metric_std: Optional[float] = None,
        error_message: str = "",
        exit_code: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        session_id: str = "default",
    ) -> RecordOutcomeResult:
        """Atomically persist episode, separate positive/negative lessons, and update EMA stats."""
        if tokens_used < 0:
            raise ValueError("tokens_used cannot be negative")
        for label, val in (("metric_before", metric_before), ("metric_after", metric_after), ("metric_std", metric_std)):
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{label} must be finite, got {val!r}")
        if outcome in (Outcome.IMPROVED, Outcome.REGRESSED) and (
            metric_before is None or metric_after is None
        ):
            raise ValueError(
                f"outcome={outcome.value} requires both metric_before and metric_after"
            )
        if metric_before is not None and metric_after is not None:
            raw_delta = metric_after - metric_before
            signed_gain = raw_delta if metric_direction == MetricDirection.MAXIMIZE else -raw_delta
            if not math.isfinite(signed_gain):
                raise ValueError(f"Metric delta must be finite, got {signed_gain!r}")
            if outcome == Outcome.IMPROVED and signed_gain <= 0.0:
                raise ValueError(
                    f"Contradictory outcome IMPROVED with non-positive gain ({signed_gain:+.6f})."
                )
            if outcome == Outcome.REGRESSED and signed_gain >= 0.0:
                raise ValueError(
                    f"Contradictory outcome REGRESSED with non-negative gain ({signed_gain:+.6f})."
                )

        now_iso = self._clock.now_iso()
        code_hash = hashlib.sha256(code_summary.encode("utf-8")).hexdigest()[:16]
        error_cat = (
            categorize_error(error_message, exit_code=exit_code)
            if (error_message or exit_code is not None)
            else ErrorCategory.NONE
        )

        # Separate lesson keys by polarity with collision-free JSON encoding (B12/S6/4.10).
        polarity = "POS" if outcome in (Outcome.IMPROVED, Outcome.SUCCEEDED) else "NEG"
        with self._store.atomic():
            if idempotency_key:
                existing_ep = self._store.get_episode_by_idempotency_key(idempotency_key)
                if existing_ep is not None:
                    stats = self._store.get_strategy_stats(
                        existing_ep.task_type, existing_ep.strategy_name
                    )
                    pol = "POS" if existing_ep.outcome in (Outcome.IMPROVED, Outcome.SUCCEEDED) else "NEG"
                    lesson = _resolve_existing_lesson(
                        self._store,
                        existing_ep.task_type,
                        existing_ep.strategy_name,
                        existing_ep.error_category,
                        pol,
                    )
                    if stats is None or lesson is None:
                        raise RuntimeError(f"Incomplete state for idempotency_key={idempotency_key}")
                    return RecordOutcomeResult(
                        episode=existing_ep,
                        lesson=lesson,
                        strategy_stats=stats,
                        deduplicated=True,
                    )

            episode_id = f"ep_{uuid.uuid4().hex[:12]}"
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
                tokens_used=int(tokens_used),
                iterations_to_pass=max(1, int(iterations_to_pass)),
                outcome=outcome,
                error_category=error_cat,
                error_message=error_message[:500],
                created_at=now_iso,
            )
            self._store.save_episode(
                episode,
                idempotency_key=idempotency_key,
                metric_std=metric_std,
                commit=False,
            )

            existing_stats = self._store.get_strategy_stats(task_type, strategy_name)
            updated_stats = update_strategy_stats(
                existing_stats, episode, self._config.evolution, now_iso
            )
            self._store.upsert_strategy_stats(updated_stats, commit=False)

            prev_lesson = _resolve_existing_lesson(
                self._store, task_type, strategy_name, error_cat, polarity
            )
            lesson_id = (
                prev_lesson.lesson_id
                if prev_lesson is not None
                else _lesson_id_json(task_type, strategy_name, error_cat.value, polarity)
            )
            pos_count = (prev_lesson.positive_count if prev_lesson else 0) + (1 if polarity == "POS" else 0)
            neg_count = (prev_lesson.negative_count if prev_lesson else 0) + (1 if polarity == "NEG" else 0)
            evidence = pos_count + neg_count
            # Confidence measures evidence strength that this specific rule holds (never punishes failure warnings!).
            confidence = round(min(0.99, max(0.30, (evidence) / (evidence + 2.0))), 4)
            rule_text = prev_lesson.rule_text if prev_lesson else extract_lesson_rule(episode)
            status = (
                StrategyStatus.PROMOTED
                if evidence >= self._config.evolution.min_promotion_runs
                else StrategyStatus.CANDIDATE
            )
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
            self._store.upsert_lesson(lesson, commit=False)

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
        """Retrieve top lessons and few-shot episodes (FTS5-backed when available)."""
        all_lessons = self._store.list_lessons(task_type=task_type, limit=500)
        fts_episodes = (
            self._store.search_episodes_fts(query, task_type=task_type, limit=50)
            if query.strip()
            else []
        )
        all_episodes = fts_episodes or self._store.list_episodes(task_type=task_type, limit=500)

        stats_map = {
            (s.task_type, s.strategy_name): s
            for s in self._store.list_strategy_stats(task_type=task_type)
        }

        def lesson_boost(ls: Lesson) -> float:
            # Failure warnings (negative_count > 0) stay competitive instead of getting buried!
            warning_bonus = 0.2 if ls.negative_count > 0 else 0.0
            return ls.confidence * 0.5 + warning_bonus

        def episode_boost(ep: Episode) -> float:
            st = stats_map.get((ep.task_type, ep.strategy_name))
            eff = st.ema_efficiency if st else 0.0
            return max(-0.5, min(1.0, eff * 0.1))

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
                    "polarity": "AVOID" if l.negative_count > 0 and l.positive_count == 0 else "WORKS",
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
                    "errorCategory": e.error_category.value,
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
