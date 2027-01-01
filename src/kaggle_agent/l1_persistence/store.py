"""SQLite WAL self-improving memory store with schema migrations, FTS5, and atomic transactions."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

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

SCHEMA_VERSION = 2


class MemoryStore:
    """Durable local SQLite store with WAL, busy_timeout, migrations, and atomic writes."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._has_fts5 = False
        self._init_and_migrate()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @contextmanager
    def atomic(self) -> Iterator[None]:
        """Run a multi-statement read-modify-write block inside BEGIN IMMEDIATE."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _init_and_migrate(self) -> None:
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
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
                metric_std REAL,
                tokens_used INTEGER NOT NULL CHECK (tokens_used >= 0),
                iterations_to_pass INTEGER NOT NULL CHECK (iterations_to_pass >= 1),
                outcome TEXT NOT NULL,
                error_category TEXT NOT NULL,
                error_message TEXT NOT NULL,
                idempotency_key TEXT UNIQUE,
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
                created_at TEXT NOT NULL,
                approved_at TEXT,
                approved_by TEXT,
                challenge_code TEXT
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

            CREATE TABLE IF NOT EXISTS session_usage (
                tenant_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                used_tokens INTEGER NOT NULL CHECK (used_tokens >= 0),
                updated_at TEXT NOT NULL,
                PRIMARY KEY (tenant_id, session_id)
            );
            """
        )
        if version < 2:
            self._ensure_column("episodes", "metric_std", "REAL")
            self._ensure_column("episodes", "idempotency_key", "TEXT")
            self._ensure_column("experiment_gates", "approved_at", "TEXT")
            self._ensure_column("experiment_gates", "approved_by", "TEXT")
            self._ensure_column("experiment_gates", "challenge_code", "TEXT")
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.commit()
        self._init_fts5()

    def _ensure_column(self, table: str, column: str, col_type: str) -> None:
        cols = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")

    def _init_fts5(self) -> None:
        try:
            self._conn.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    episode_id UNINDEXED,
                    search_text
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(
                    lesson_id UNINDEXED,
                    search_text
                );
                """
            )
            # R3 + N2 + 3.3: Gate backfill behind O(N) count/NULL checks and materialize IDs into a TEMP TABLE
            # inside BEGIN IMMEDIATE to avoid O(N*M) correlated FTS5 scans and concurrent double-backfills.
            with self.atomic():
                self._backfill_fts_table(
                    base_table="episodes",
                    fts_table="episodes_fts",
                    id_col="episode_id",
                    text_expr="e.task_type || ' ' || e.strategy_name || ' ' || e.task_description || ' ' || e.code_summary",
                    temp_table="_ok_ep_ids",
                )
                self._backfill_fts_table(
                    base_table="lessons",
                    fts_table="lessons_fts",
                    id_col="lesson_id",
                    text_expr="e.task_type || ' ' || e.strategy_name || ' ' || e.error_category || ' ' || e.rule_text",
                    temp_table="_ok_ls_ids",
                )
            self._has_fts5 = True
        except sqlite3.OperationalError:
            if self._conn.in_transaction:
                self._conn.rollback()
            self._has_fts5 = False

    def _backfill_fts_table(
        self,
        *,
        base_table: str,
        fts_table: str,
        id_col: str,
        text_expr: str,
        temp_table: str,
    ) -> None:
        base_count = int(self._conn.execute(f"SELECT COUNT(*) FROM {base_table}").fetchone()[0])
        fts_count = int(self._conn.execute(f"SELECT COUNT(*) FROM {fts_table}").fetchone()[0])
        has_null = (
            self._conn.execute(f"SELECT 1 FROM {fts_table} WHERE search_text IS NULL LIMIT 1").fetchone()
            is not None
        )
        if base_count == fts_count and not has_null:
            return
        if has_null:
            self._conn.execute(f"DELETE FROM {fts_table} WHERE search_text IS NULL")
        self._conn.execute(f"DROP TABLE IF EXISTS temp.{temp_table}")
        self._conn.execute(f"CREATE TEMP TABLE {temp_table} (id TEXT PRIMARY KEY)")
        self._conn.execute(
            f"INSERT OR IGNORE INTO temp.{temp_table} (id) "
            f"SELECT {id_col} FROM {fts_table} WHERE search_text IS NOT NULL"
        )
        self._conn.execute(
            f"INSERT INTO {fts_table} ({id_col}, search_text) "
            f"SELECT e.{id_col}, {text_expr} FROM {base_table} e "
            f"WHERE e.{id_col} NOT IN (SELECT id FROM temp.{temp_table})"
        )
        self._conn.execute(f"DROP TABLE IF EXISTS temp.{temp_table}")

    def count_episodes(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def count_lessons(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM lessons").fetchone()[0])

    def count_ideas(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM idea_pool").fetchone()[0])

    def count_gates(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM experiment_gates").fetchone()[0])

    def get_session_used(self, tenant_id: str, session_id: str) -> int:
        row = self._conn.execute(
            "SELECT used_tokens FROM session_usage WHERE tenant_id = ? AND session_id = ?",
            (tenant_id or "default", session_id or "default"),
        ).fetchone()
        return int(row["used_tokens"]) if row else 0

    def add_session_used(self, tenant_id: str, session_id: str, tokens: int, now_iso: str) -> int:
        if tokens < 0:
            raise ValueError("tokens cannot be negative")
        t_id = tenant_id or "default"
        s_id = session_id or "default"
        with self.atomic():
            self._conn.execute(
                """
                INSERT INTO session_usage (tenant_id, session_id, used_tokens, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(tenant_id, session_id) DO UPDATE SET
                    used_tokens = used_tokens + excluded.used_tokens,
                    updated_at = excluded.updated_at
                """,
                (t_id, s_id, tokens, now_iso),
            )
            row = self._conn.execute(
                "SELECT used_tokens FROM session_usage WHERE tenant_id = ? AND session_id = ?",
                (t_id, s_id),
            ).fetchone()
            return int(row["used_tokens"])

    def reset_session_used(self, tenant_id: str, session_id: Optional[str] = None) -> int:
        """Reset cumulative session token usage without touching memory tables (fixes Finding B)."""
        t_id = tenant_id or "default"
        with self.atomic():
            if session_id:
                cur = self._conn.execute(
                    "DELETE FROM session_usage WHERE tenant_id = ? AND session_id = ?",
                    (t_id, session_id),
                )
            else:
                cur = self._conn.execute(
                    "DELETE FROM session_usage WHERE tenant_id = ?",
                    (t_id,),
                )
            return int(cur.rowcount)

    def list_sessions(self) -> List[dict]:
        rows = self._conn.execute(
            "SELECT tenant_id, session_id, used_tokens, updated_at FROM session_usage ORDER BY updated_at DESC"
        ).fetchall()
        return [
            {
                "tenantId": r["tenant_id"],
                "sessionId": r["session_id"],
                "usedTokens": r["used_tokens"],
                "updatedAt": r["updated_at"],
            }
            for r in rows
        ]

    def get_episode_by_idempotency_key(self, key: str) -> Optional[Episode]:
        row = self._conn.execute(
            "SELECT * FROM episodes WHERE idempotency_key = ?", (key,)
        ).fetchone()
        return self._row_to_episode(row) if row else None

    def save_episode(
        self,
        episode: Episode,
        idempotency_key: Optional[str] = None,
        metric_std: Optional[float] = None,
        commit: bool = True,
    ) -> None:
        try:
            self._conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, competition, task_type, strategy_name, task_description,
                    code_summary, code_hash, metric_name, metric_direction, metric_before,
                    metric_after, metric_std, tokens_used, iterations_to_pass, outcome,
                    error_category, error_message, idempotency_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    metric_std,
                    episode.tokens_used,
                    episode.iterations_to_pass,
                    episode.outcome.value,
                    episode.error_category.value,
                    episode.error_message,
                    idempotency_key,
                    episode.created_at,
                ),
            )
            if self._has_fts5:
                text = f"{episode.task_type} {episode.strategy_name} {episode.task_description} {episode.code_summary}"
                self._conn.execute(
                    "INSERT INTO episodes_fts (episode_id, search_text) VALUES (?, ?)",
                    (episode.episode_id, text),
                )
            if commit:
                self._conn.commit()
        except Exception:
            if commit:
                self._conn.rollback()
            raise

    def search_episodes_fts(
        self,
        query: str,
        task_type: Optional[str] = None,
        limit: int = 20,
    ) -> List[Episode]:
        if not self._has_fts5 or not query.strip():
            return []
        import re as _re

        tokens = [t for t in _re.findall(r"[A-Za-z0-9_]+", query) if len(t) > 1]
        safe_q = " OR ".join(f'"{t}"' for t in tokens)
        if not safe_q:
            return []
        try:
            if task_type:
                rows = self._conn.execute(
                    """
                    SELECT e.* FROM episodes_fts f
                    JOIN episodes e ON e.episode_id = f.episode_id
                    WHERE episodes_fts MATCH ? AND e.task_type = ?
                    ORDER BY bm25(episodes_fts)
                    LIMIT ?
                    """,
                    (safe_q, task_type, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT e.* FROM episodes_fts f
                    JOIN episodes e ON e.episode_id = f.episode_id
                    WHERE episodes_fts MATCH ?
                    ORDER BY bm25(episodes_fts)
                    LIMIT ?
                    """,
                    (safe_q, limit),
                ).fetchall()
            return [self._row_to_episode(r) for r in rows]
        except sqlite3.OperationalError:
            return []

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
        return [self._row_to_episode(r) for r in rows]

    @staticmethod
    def _row_to_episode(r: sqlite3.Row) -> Episode:
        return Episode(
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

    def upsert_strategy_stats(self, stats: StrategyStats, commit: bool = True) -> None:
        try:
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
            if commit:
                self._conn.commit()
        except Exception:
            if commit:
                self._conn.rollback()
            raise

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
        return self._row_to_lesson(row) if row else None

    def upsert_lesson(self, lesson: Lesson, commit: bool = True) -> None:
        try:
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
            if self._has_fts5:
                self._conn.execute("DELETE FROM lessons_fts WHERE lesson_id = ?", (lesson.lesson_id,))
                text = f"{lesson.task_type} {lesson.strategy_name} {lesson.error_category.value} {lesson.rule_text}"
                self._conn.execute(
                    "INSERT INTO lessons_fts (lesson_id, search_text) VALUES (?, ?)",
                    (lesson.lesson_id, text),
                )
            if commit:
                self._conn.commit()
        except Exception:
            if commit:
                self._conn.rollback()
            raise

    def list_lessons(self, task_type: Optional[str] = None, limit: int = 200) -> List[Lesson]:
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
        try:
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
        except Exception:
            self._conn.rollback()
            raise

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

    def save_gate_record(self, rec: ExperimentGateRecord, challenge_code: Optional[str] = None) -> None:
        try:
            self._conn.execute(
                """
                INSERT INTO experiment_gates (
                    gate_id, competition, specialist_id, metric_before, metric_after,
                    metric_gain, verdict, approval_status, submission_file, reason,
                    created_at, challenge_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    challenge_code,
                ),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def get_gate_record(self, gate_id: str) -> Optional[ExperimentGateRecord]:
        row = self._conn.execute(
            "SELECT * FROM experiment_gates WHERE gate_id = ?", (gate_id,)
        ).fetchone()
        return self._row_to_gate(row) if row else None

    def get_gate_challenge(self, gate_id: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT challenge_code FROM experiment_gates WHERE gate_id = ?", (gate_id,)
        ).fetchone()
        return str(row["challenge_code"]) if row and row["challenge_code"] else None

    def set_gate_approval(
        self,
        gate_id: str,
        status: ApprovalStatus,
        approved_at: Optional[str] = None,
        approved_by: Optional[str] = None,
        commit: bool = True,
    ) -> Optional[ExperimentGateRecord]:
        try:
            self._conn.execute(
                """
                UPDATE experiment_gates
                SET approval_status = ?, approved_at = ?, approved_by = ?
                WHERE gate_id = ?
                """,
                (status.value, approved_at, approved_by, gate_id),
            )
            if commit:
                self._conn.commit()
        except Exception:
            if commit:
                self._conn.rollback()
            raise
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
            """
            SELECT COUNT(*) AS cnt FROM experiment_gates
            WHERE competition = ?
              AND approval_status = ?
              AND COALESCE(approved_at, created_at) LIKE ?
            """,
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

    def upsert_router_weight(self, rw: RouterWeight, commit: bool = True) -> None:
        try:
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
            if commit:
                self._conn.commit()
        except Exception:
            if commit:
                self._conn.rollback()
            raise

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
