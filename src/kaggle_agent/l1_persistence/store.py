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
from kaggle_agent.l4_model.specialists import (
    ApprovalStatus,
    ExperimentGateRecord,
    GateVerdict,
    IdeaEntry,
    RouterWeight,
    TaskModality,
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

            CREATE TABLE IF NOT EXISTS idea_pool (
                idea_id TEXT PRIMARY KEY,
                competition TEXT NOT NULL,
                source_type TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                score_hint REAL,
                adopted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_idea_pool_comp ON idea_pool (competition, created_at DESC);

            CREATE TABLE IF NOT EXISTS experiment_gates (
                gate_id TEXT PRIMARY KEY,
                competition TEXT NOT NULL,
                specialist_id TEXT NOT NULL,
                metric_before REAL NOT NULL,
                metric_after REAL NOT NULL,
                metric_gain REAL NOT NULL,
                verdict TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                submission_file TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_gates_comp ON experiment_gates (competition, created_at DESC);

            CREATE TABLE IF NOT EXISTS router_weights (
                modality TEXT NOT NULL,
                specialist_id TEXT NOT NULL,
                weight REAL NOT NULL,
                runs INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (modality, specialist_id)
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

    def save_idea(self, idea: IdeaEntry) -> None:
        self._conn.execute(
            """
            INSERT INTO idea_pool (
                idea_id, competition, source_type, title, summary, score_hint, adopted, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                idea.idea_id,
                idea.competition,
                idea.source_type,
                idea.title,
                idea.summary,
                idea.score_hint,
                1 if idea.adopted else 0,
                idea.created_at,
            ),
        )
        self._conn.commit()

    def list_ideas(self, competition: Optional[str] = None, limit: int = 200) -> List[IdeaEntry]:
        if competition:
            rows = self._conn.execute(
                "SELECT * FROM idea_pool WHERE competition = ? ORDER BY created_at DESC LIMIT ?",
                (competition, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM idea_pool ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            IdeaEntry(
                idea_id=r["idea_id"],
                competition=r["competition"],
                source_type=r["source_type"],
                title=r["title"],
                summary=r["summary"],
                score_hint=r["score_hint"],
                adopted=bool(r["adopted"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def save_gate_record(self, rec: ExperimentGateRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO experiment_gates (
                gate_id, competition, specialist_id, metric_before, metric_after,
                metric_gain, verdict, approval_status, submission_file, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.gate_id,
                rec.competition,
                rec.specialist_id,
                rec.metric_before,
                rec.metric_after,
                rec.metric_gain,
                rec.verdict.value,
                rec.approval_status.value,
                rec.submission_file,
                rec.reason,
                rec.created_at,
            ),
        )
        self._conn.commit()

    def get_gate_record(self, gate_id: str) -> Optional[ExperimentGateRecord]:
        row = self._conn.execute(
            "SELECT * FROM experiment_gates WHERE gate_id = ?", (gate_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_gate(row)

    def set_gate_approval(self, gate_id: str, status: ApprovalStatus) -> Optional[ExperimentGateRecord]:
        self._conn.execute(
            "UPDATE experiment_gates SET approval_status = ? WHERE gate_id = ?",
            (status.value, gate_id),
        )
        self._conn.commit()
        return self.get_gate_record(gate_id)

    def list_gate_records(self, competition: Optional[str] = None, limit: int = 100) -> List[ExperimentGateRecord]:
        if competition:
            rows = self._conn.execute(
                "SELECT * FROM experiment_gates WHERE competition = ? ORDER BY created_at DESC LIMIT ?",
                (competition, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM experiment_gates ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_gate(r) for r in rows]

    def count_approved_today(self, competition: str, day_prefix: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM experiment_gates WHERE competition = ? AND approval_status = ? AND created_at LIKE ?",
            (competition, ApprovalStatus.APPROVED.value, f"{day_prefix}%"),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    @staticmethod
    def _row_to_gate(row: sqlite3.Row) -> ExperimentGateRecord:
        return ExperimentGateRecord(
            gate_id=row["gate_id"],
            competition=row["competition"],
            specialist_id=row["specialist_id"],
            metric_before=row["metric_before"],
            metric_after=row["metric_after"],
            metric_gain=row["metric_gain"],
            verdict=GateVerdict(row["verdict"]),
            approval_status=ApprovalStatus(row["approval_status"]),
            submission_file=row["submission_file"],
            reason=row["reason"],
            created_at=row["created_at"],
        )

    def get_router_weight(self, modality: TaskModality, specialist_id: str) -> Optional[RouterWeight]:
        row = self._conn.execute(
            "SELECT * FROM router_weights WHERE modality = ? AND specialist_id = ?",
            (modality.value, specialist_id),
        ).fetchone()
        if row is None:
            return None
        return RouterWeight(
            modality=TaskModality(row["modality"]),
            specialist_id=row["specialist_id"],
            weight=row["weight"],
            runs=row["runs"],
            wins=row["wins"],
            updated_at=row["updated_at"],
        )

    def upsert_router_weight(self, rw: RouterWeight) -> None:
        self._conn.execute(
            """
            INSERT INTO router_weights (modality, specialist_id, weight, runs, wins, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(modality, specialist_id) DO UPDATE SET
                weight = excluded.weight,
                runs = excluded.runs,
                wins = excluded.wins,
                updated_at = excluded.updated_at
            """,
            (rw.modality.value, rw.specialist_id, rw.weight, rw.runs, rw.wins, rw.updated_at),
        )
        self._conn.commit()

    def list_router_weights(self, modality: Optional[TaskModality] = None) -> List[RouterWeight]:
        if modality:
            rows = self._conn.execute(
                "SELECT * FROM router_weights WHERE modality = ? ORDER BY weight DESC",
                (modality.value,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM router_weights ORDER BY modality, weight DESC"
            ).fetchall()
        return [
            RouterWeight(
                modality=TaskModality(r["modality"]),
                specialist_id=r["specialist_id"],
                weight=r["weight"],
                runs=r["runs"],
                wins=r["wins"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]
