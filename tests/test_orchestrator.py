"""Tests for the 10-specialist Meta-Orchestrator, Idea Pool, keep-revert gate, and router evolution."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import FixedClock
from kaggle_agent.l3_strategy.router import SPECIALIST_REGISTRY
from kaggle_agent.l4_model.config import AgentConfig
from kaggle_agent.l4_model.memory import MetricDirection, Outcome
from kaggle_agent.l4_model.specialists import ApprovalStatus, GateVerdict, TaskModality
from kaggle_agent.l6_guard.orchestrator import MetaOrchestrator
from kaggle_agent.l7_surface.cli import main


class TestMetaOrchestrator(unittest.TestCase):
    def test_all_ten_specialists_registered(self) -> None:
        self.assertEqual(len(SPECIALIST_REGISTRY), 10)
        ids = {s.specialist_id for s in SPECIALIST_REGISTRY}
        self.assertEqual(
            ids,
            {
                "mlevolve", "mlexpert", "comind", "kapso", "loongflow",
                "aibuildai", "mle_star", "autokaggle", "researchforge", "automlgen",
            },
        )

    def test_routing_and_learned_weight_evolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mem.sqlite3"
            cfg = AgentConfig(db_path=str(db_path))
            with MemoryStore(db_path) as store:
                orch = MetaOrchestrator(cfg, store, clock=FixedClock())

                r_tab = orch.route(competition="glass-2026", modality=TaskModality.TABULAR)
                self.assertEqual(r_tab.primary_specialist, "autokaggle")
                self.assertEqual(r_tab.safety_gate, "researchforge")

                r_live = orch.route(competition="live-comp", modality=TaskModality.CV, is_live=True)
                self.assertEqual(r_live.primary_specialist, "comind")

                r_cold = orch.route(competition="new-comp", modality=TaskModality.NLP, is_cold_start=True)
                self.assertEqual(r_cold.primary_specialist, "mle_star")

                # Boost loongflow on TABULAR with repeated wins until it overtakes autokaggle.
                for _ in range(4):
                    orch.record_specialist_result(
                        modality=TaskModality.TABULAR,
                        specialist_id="loongflow",
                        outcome=Outcome.IMPROVED,
                        tokens_used=2000,
                    )
                r_after = orch.route(competition="glass-2026", modality=TaskModality.TABULAR)
                self.assertEqual(r_after.primary_specialist, "loongflow")

    def test_idea_pool_and_keep_revert_gate_with_daily_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mem.sqlite3"
            cfg = AgentConfig(db_path=str(db_path))
            with MemoryStore(db_path) as store:
                orch = MetaOrchestrator(cfg, store, clock=FixedClock(), daily_submission_limit=1)
                orch.add_idea(
                    competition="glass-2026",
                    source_type="notebook",
                    title="Oxide density ratios",
                    summary="SiO2/Al2O3 ratio improved CV across LightGBM and CatBoost",
                    score_hint=0.84,
                )
                found = orch.search_ideas("oxide ratio catboost", competition="glass-2026")
                self.assertEqual(len(found), 1)
                self.assertIn("Oxide", found[0].title)

                # REVERT gate cannot be approved
                g_rev = orch.propose_gate(
                    competition="glass-2026",
                    specialist_id="mlevolve",
                    metric_before=0.80,
                    metric_after=0.79,
                    direction=MetricDirection.MAXIMIZE,
                )
                self.assertEqual(g_rev.verdict, GateVerdict.REVERT)
                with self.assertRaises(ValueError):
                    orch.approve_submission(g_rev.gate_id, ApprovalStatus.APPROVED)

                # KEEP gate can be approved once; second approval hits daily quota cap (1)
                g1 = orch.propose_gate(
                    competition="glass-2026",
                    specialist_id="mlevolve",
                    metric_before=0.80,
                    metric_after=0.85,
                )
                self.assertEqual(g1.verdict, GateVerdict.KEEP)
                approved = orch.approve_submission(
                    g1.gate_id,
                    ApprovalStatus.APPROVED,
                    confirm_code=store.get_gate_challenge(g1.gate_id),
                )
                self.assertEqual(approved.approval_status, ApprovalStatus.APPROVED)

                g2 = orch.propose_gate(
                    competition="glass-2026",
                    specialist_id="loongflow",
                    metric_before=0.85,
                    metric_after=0.87,
                )
                with self.assertRaises(ValueError):
                    orch.approve_submission(
                        g2.gate_id,
                        ApprovalStatus.APPROVED,
                        confirm_code=store.get_gate_challenge(g2.gate_id),
                    )

    def test_cli_specialists_and_route(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "KAGGLE_AGENT_DB_PATH": str(Path(tmp) / "mem.sqlite3"),
                "KAGGLE_AGENT_AUDIT_PATH": str(Path(tmp) / "audit.jsonl"),
            }
            buf = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(buf):
                code = main(["specialists"])
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["count"], 10)

            buf2 = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(buf2):
                code2 = main(["route", "--competition", "glass-2026", "--modality", "tabular", "--live"])
            self.assertEqual(code2, 0)
            route_payload = json.loads(buf2.getvalue())
            self.assertEqual(route_payload["primarySpecialist"], "comind")
            self.assertEqual(route_payload["safetyGate"], "researchforge")


if __name__ == "__main__":
    unittest.main()
