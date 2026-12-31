"""Tests for L2 local specialist inspector and L6 unified MasterEngine."""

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
from kaggle_agent.l2_adapter.specialists_fs import inspect_specialist_dir
from kaggle_agent.l4_model.config import AgentConfig
from kaggle_agent.l4_model.messages import GuardDecision
from kaggle_agent.l4_model.specialists import TaskModality
from kaggle_agent.l6_guard.master import MasterEngine
from kaggle_agent.l7_surface.cli import main


class TestMasterEngine(unittest.TestCase):
    def test_inspect_specialist_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                inspect_specialist_dir(tmp, "../escape")

    def test_doctor_and_master_pipeline_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_dir = Path(tmp) / "specialists"
            fake_repo = spec_dir / "mlevolve"
            fake_repo.mkdir(parents=True)
            (fake_repo / "README.md").write_text("hi", encoding="utf-8")
            (fake_repo / "LICENSE").write_text("Apache-2.0", encoding="utf-8")
            (fake_repo / "run.py").write_text("pass", encoding="utf-8")

            csv_path = Path(tmp) / "train.csv"
            csv_path.write_text("id,x,target\n1,2.5,0\n2,3.5,1\n", encoding="utf-8")

            db_path = Path(tmp) / "mem.sqlite3"
            cfg = AgentConfig(db_path=str(db_path))
            with MemoryStore(db_path) as store:
                engine = MasterEngine(cfg, store, specialists_dir=str(spec_dir), clock=FixedClock())
                doc = engine.doctor()
                self.assertEqual(doc["totalSpecialists"], 10)
                self.assertEqual(doc["installedCount"], 1)

                res = engine.run(
                    competition="glass-2026",
                    modality=TaskModality.TABULAR,
                    metric="accuracy",
                    csv_path=str(csv_path),
                    target_column="target",
                    is_live=True,
                )
                self.assertIn(res.decision, (GuardDecision.ALLOW, GuardDecision.SHRINK))
                self.assertEqual(res.primary_specialist, "comind")
                self.assertEqual(res.safety_gate, "researchforge")
                self.assertEqual(res.payload["dataProfile"]["rows"], 2)
                self.assertIn("tokenguard", res.payload)

    def test_cli_doctor_and_master(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "KAGGLE_AGENT_DB_PATH": str(Path(tmp) / "mem.sqlite3"),
                "KAGGLE_AGENT_AUDIT_PATH": str(Path(tmp) / "audit.jsonl"),
            }
            buf = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(buf):
                code = main(["doctor", "--specialists-dir", str(Path(tmp) / "missing")])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(buf.getvalue())["totalSpecialists"], 10)

            buf2 = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(buf2):
                code2 = main(
                    ["master", "--competition", "glass-2026", "--modality", "tabular", "--metric", "accuracy", "--live"]
                )
            self.assertEqual(code2, 0)
            payload = json.loads(buf2.getvalue())
            self.assertEqual(payload["route"]["primarySpecialist"], "comind")
            self.assertEqual(payload["tokenguard"]["decision"], "ALLOW")


if __name__ == "__main__":
    unittest.main()
