"""Integration tests for L1 persistence, L6 PreflightGuard, and SelfImprovementEngine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.ledger import SessionLedger
from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import FixedClock
from kaggle_agent.l4_model.config import AgentConfig, ModelSpec, TokenGuardConfig
from kaggle_agent.l4_model.memory import MetricDirection, Outcome
from kaggle_agent.l4_model.messages import ContextMessage, GuardDecision, Priority
from kaggle_agent.l6_guard.preflight import PreflightGuard
from kaggle_agent.l6_guard.self_improve import SelfImprovementEngine


class TestPersistenceAndGuard(unittest.TestCase):
    def test_audit_redacts_and_hash_chains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "audit.jsonl"
            logger = AuditLogger(audit_path, clock=FixedClock())
            e1 = logger.emit("guard_allowed", "s1", {"api_key": "secret123", "tokens": 42})
            e2 = logger.emit("guard_rejected", "s1", {"raw_prompt": "do not log"})
            self.assertEqual(e1["details"]["api_key"], "[REDACTED]")
            self.assertEqual(e2["details"]["raw_prompt"], "[REDACTED]")
            self.assertEqual(e2["prev_hash"], e1["event_hash"])
            lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[1])["prev_hash"], json.loads(lines[0])["event_hash"])

    def test_session_ledger_lru_and_partitioning(self) -> None:
        ledger = SessionLedger(default_limit=100, max_sessions=2)
        s1 = ledger.record("t1", "a", 40)
        self.assertEqual(s1.remaining_tokens, 60)
        ledger.record("t2", "b", 10)
        ledger.record("t3", "c", 20)
        # (t1, a) should be evicted due to max_sessions=2
        self.assertEqual(ledger.snapshot("t1", "a").used_tokens, 0)

    def test_preflight_allow_shrink_reject(self) -> None:
        cfg = AgentConfig(
            default_model="tiny",
            max_session_tokens=5000,
            tokenguard=TokenGuardConfig(safety_margin_ratio=0.10, default_output_reserve=50, max_tool_output_chars=80),
            models={"tiny": ModelSpec(model_id="tiny", context_window=300, output_reserve=50)},
        )
        guard = PreflightGuard(cfg)

        ok_res = guard.evaluate([ContextMessage(id="m1", role="user", content="short prompt")], model_id="tiny")
        self.assertEqual(ok_res.decision, GuardDecision.ALLOW)

        shrink_res = guard.evaluate(
            [
                ContextMessage(id="p", role="system", content="Keep invariants", pinned=True),
                ContextMessage(id="t", role="tool", content="Z" * 1500, priority=Priority.TOOL_OUTPUT),
            ],
            model_id="tiny",
        )
        self.assertEqual(shrink_res.decision, GuardDecision.SHRINK)

        reject_res = guard.evaluate(
            [ContextMessage(id="p", role="system", content="A" * 2000, pinned=True)],
            model_id="tiny",
        )
        self.assertEqual(reject_res.decision, GuardDecision.REJECT)

    def test_self_improvement_loop_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mem.sqlite3"
            audit_path = Path(tmp) / "audit.jsonl"
            cfg = AgentConfig(db_path=str(db_path), audit_path=str(audit_path))
            with MemoryStore(db_path) as store:
                engine = SelfImprovementEngine(cfg, store, clock=FixedClock(), audit=AuditLogger(audit_path))
                for _ in range(5):
                    engine.record_episode(
                        competition="glass-2026",
                        task_type="feature_eng",
                        strategy_name="oxide_ratios",
                        task_description="Create chemical oxide ratio features",
                        code_summary="Si/Al and Mg/Ca ratios with inside-fold RobustScaler",
                        metric_name="accuracy",
                        metric_direction=MetricDirection.MAXIMIZE,
                        metric_before=0.78,
                        metric_after=0.84,
                        outcome=Outcome.IMPROVED,
                        tokens_used=1500,
                        iterations_to_pass=1,
                    )
                report = engine.evolution_report()
                self.assertEqual(report["promotedCount"], 1)
                plan = engine.generate_plan("glass-2026", "accuracy")
                fe_task = next(t for t in plan if t.task_type == "feature_eng")
                self.assertIn("oxide_ratios", fe_task.strategy_hint)
                ctx = engine.retrieve_context("oxide ratio scaling", task_type="feature_eng")
                self.assertGreaterEqual(len(ctx["lessons"]), 1)
                self.assertGreaterEqual(len(ctx["fewShots"]), 1)


if __name__ == "__main__":
    unittest.main()
