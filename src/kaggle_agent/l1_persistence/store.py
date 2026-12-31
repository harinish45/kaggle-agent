"""SQLite WAL self-improving memory store (zero MongoDB/Chroma/Docker required)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

from kaggle_agent.l4_model.memory import (
    Episode,
    ErrorCategory,
    Lesson,
    MetricDirection,
    Outcome,
    StrategyStats,
    StrategyStatus,
)


class MemoryStore:
    """Durable local SQLite store for episodes, learned lessons, and strategy stats."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                competition TEXT NOT NULL,
                task_type TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                task_description TEXT NOT NULL,
                code_summary TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_direction TEXT NOT NULL,
                metric_before REAL,
                metric_after REAL,
                tokens_used INTEGER NOT NULL CHECK (tokens_used >= 0),
                iterations_to_pass INTEGER NOT NULL CHECK (iterations_to_pass >= 1),
                outcome TEXT NOT NULL,
                error_category TEXT NOT NULL,
                error_message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_episodes_task_type ON episodes (task_type, created_at DESC);

            CREATE TABLE IF NOT EXISTS lessons (
                lesson_id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                task_type TEXT NOT NULL,
                error_category TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                rule_text TEXT NOT NULL,
                confidence REAL NOT NULL,
                evidence_count INTEGER NOT NULL,
                positive_count INTEGER NOT NULL,
                negative_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_lessons_task_status ON lessons (task_type, status);

            CREATE TABLE IF NOT EXISTS strategy_stats (
                task_type TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                runs INTEGER NOT NULL,
                successes INTEGER NOT NULL,
                improvements INTEGER NOT NULL,
                failures INTEGER NOT NULL,
                ema_efficiency REAL NOT NULL,
                avg_tokens REAL NOT NULL,
                avg_iterations REAL NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (task_type, strategy_name)
            );
            """
        )
        self._conn.commit()

    def save_episode(self, episode: Episode) -> None:
        self._conn.execute(
            """
            INSERT INTO episodes (
                episode_id, competition, task_type, strategy_name, task_description,
                code_summary, code_hash, metric_name, metric_direction, metric_before,
                metric_after, tokens_used, iterations_to_pass, outcome, error_category,
                error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                episode.episode_id,
                episode.competition,
                episode.task_type,
                episode.strategy_name,
                episode.task_description,
                episode.code_summary,
                episode.code_hash,
                episode.metric_name,
                episode.metric_direction.value,
                episode.metric_before,
                episode.metric_after,
                episode.tokens_used,
                episode.iterations_to_pass,
                episode.outcome.value,
                episode.error_category.value,
                episode.error_message,
                episode.created_at,
            ),
        )
        self._conn.commit()

    def list_episodes(self, task_type: Optional[str] = None, limit: int = 200) -> List[Episode]:
        if task_type:
            rows = self._conn.execute(
                "SELECT * FROM episodes WHERE task_type = ? ORDER BY created_at DESC LIMIT ?",
                (task_type, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            Episode(
                episode_id=r["episode_id"],
                competition=r["competition"],
                task_type=r["task_type"],
                strategy_name=r["strategy_name"],
                task_description=r["task_description"],
                code_summary=r["code_summary"],
                code_hash=r["code_hash"],
                metric_name=r["metric_name"],
                metric_direction=MetricDirection(r["metric_direction"]),
                metric_before=r["metric_before"],
                metric_after=r["metric_after"],
                tokens_used=r["tokens_used"],
                iterations_to_pass=r["iterations_to_pass"],
                outcome=Outcome(r["outcome"]),
                error_category=ErrorCategory(r["error_category"]),
                error_message=r["error_message"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_strategy_stats(self, task_type: str, strategy_name: str) -> Optional[StrategyStats]:
        row = self._conn.execute(
            "SELECT * FROM strategy_stats WHERE task_type = ? AND strategy_name = ?",
            (task_type, strategy_name),
        ).fetchone()
        if row is None:
            return None
        return StrategyStats(
            task_type=row["task_type"],
            strategy_name=row["strategy_name"],
            runs=row["runs"],
            successes=row["successes"],
            improvements=row["improvements"],
            failures=row["failures"],
            ema_efficiency=row["ema_efficiency"],
            avg_tokens=row["avg_tokens"],
            avg_iterations=row["avg_iterations"],
            status=StrategyStatus(row["status"]),
            updated_at=row["updated_at"],
        )

    def upsert_strategy_stats(self, stats: StrategyStats) -> None:
        self._conn.execute(
            """
            INSERT INTO strategy_stats (
                task_type, strategy_name, runs, successes, improvements, failures,
                ema_efficiency, avg_tokens, avg_iterations, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_type, strategy_name) DO UPDATE SET
                runs = excluded.runs,
                successes = excluded.successes,
                improvements = excluded.improvements,
                failures = excluded.failures,
                ema_efficiency = excluded.ema_efficiency,
                avg_tokens = excluded.avg_tokens,
                avg_iterations = excluded.avg_iterations,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                stats.task_type,
                stats.strategy_name,
                stats.runs,
                stats.successes,
                stats.improvements,
                stats.failures,
                stats.ema_efficiency,
                stats.avg_tokens,
                stats.avg_iterations,
                stats.status.value,
                stats.updated_at,
            ),
        )
        self._conn.commit()

    def list_strategy_stats(self, task_type: Optional[str] = None) -> List[StrategyStats]:
        if task_type:
            rows = self._conn.execute(
                "SELECT * FROM strategy_stats WHERE task_type = ? ORDER BY ema_efficiency DESC",
                (task_type,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM strategy_stats ORDER BY ema_efficiency DESC"
            ).fetchall()
        return [
            StrategyStats(
                task_type=r["task_type"],
                strategy_name=r["strategy_name"],
                runs=r["runs"],
                successes=r["successes"],
                improvements=r["improvements"],
                failures=r["failures"],
                ema_efficiency=r["ema_efficiency"],
                avg_tokens=r["avg_tokens"],
                avg_iterations=r["avg_iterations"],
                status=StrategyStatus(r["status"]),
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_lesson(self, lesson_id: str) -> Optional[Lesson]:
        row = self._conn.execute(
            "SELECT * FROM lessons WHERE lesson_id = ?", (lesson_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_lesson(row)

    def upsert_lesson(self, lesson: Lesson) -> None:
        self._conn.execute(
            """
            INSERT INTO lessons (
                lesson_id, scope, task_type, error_category, strategy_name,
                rule_text, confidence, evidence_count, positive_count,
                negative_count, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lesson_id) DO UPDATE SET
                rule_text = excluded.rule_text,
                confidence = excluded.confidence,
                evidence_count = excluded.evidence_count,
                positive_count = excluded.positive_count,
                negative_count = excluded.negative_count,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                lesson.lesson_id,
                lesson.scope,
                lesson.task_type,
                lesson.error_category.value,
                lesson.strategy_name,
                lesson.rule_text,
                lesson.confidence,
                lesson.evidence_count,
                lesson.positive_count,
                lesson.negative_count,
                lesson.status.value,
                lesson.updated_at,
            ),
        )
        self._conn.commit()

    def list_lessons(self, task_type: Optional[str] = None, limit: int = 100) -> List[Lesson]:
        if task_type:
            rows = self._conn.execute(
                "SELECT * FROM lessons WHERE task_type = ? ORDER BY confidence DESC, evidence_count DESC LIMIT ?",
                (task_type, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM lessons ORDER BY confidence DESC, evidence_count DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_lesson(r) for r in rows]

    @staticmethod
    def _row_to_lesson(row: sqlite3.Row) -> Lesson:
        return Lesson(
            lesson_id=row["lesson_id"],
            scope=row["scope"],
            task_type=row["task_type"],
            error_category=ErrorCategory(row["error_category"]),
            strategy_name=row["strategy_name"],
            rule_text=row["rule_text"],
            confidence=row["confidence"],
            evidence_count=row["evidence_count"],
            positive_count=row["positive_count"],
            negative_count=row["negative_count"],
            status=StrategyStatus(row["status"]),
            updated_at=row["updated_at"],
        )
