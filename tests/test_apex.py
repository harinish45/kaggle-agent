"""Unit and CLI tests for APEX-10 ROUTER-10, 40% kill-switch, and META-EVALUATOR."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kaggle_agent.l3_strategy.apex import (
    build_task_signature,
    laplace_smoothed_medal_rate,
    route_apex,
    run_meta_evaluator,
    should_kill_primary,
)
from kaggle_agent.l7_surface.cli import main


class TestApex10(unittest.TestCase):
    def test_signature_and_routing_rules(self) -> None:
        sig = build_task_signature("tabular", "balanced_accuracy", 214, 10, False)
        self.assertEqual(sig, "tabular/balanced_accuracy/xs/narrow/false")

        r_cpu = route_apex(domain="tabular", metric="accuracy", n_rows=500, n_cols=10, has_gpu=False, budget_hours=4.0)
        self.assertEqual(r_cpu["primary"], "mlexpert")
        self.assertNotEqual(r_cpu["primary"], r_cpu["challenger"])

        r_live = route_apex(domain="cv", metric="auc", n_rows=50000, n_cols=5, has_public_nb=True, deadline_days=3.0, has_gpu=True)
        self.assertEqual(r_live["primary"], "comind")
        self.assertNotEqual(r_live["primary"], r_live["challenger"])

        r_prior = route_apex(domain="nlp", metric="logloss", n_rows=50000, n_cols=10, prior_winner="loongflow", has_gpu=True)
        self.assertEqual(r_prior["primary"], "loongflow")
        self.assertNotEqual(r_prior["primary"], r_prior["challenger"])

    def test_kill_switch_and_laplace_meta_evaluator(self) -> None:
        self.assertFalse(should_kill_primary(0.35, on_pace_to_improve=False)["killPrimary"])
        self.assertFalse(should_kill_primary(0.50, on_pace_to_improve=True)["killPrimary"])
        self.assertTrue(should_kill_primary(0.40, on_pace_to_improve=False)["killPrimary"])

        # Laplace n=5: (2 + 5*0.5) / (2 + 5) = 4.5 / 7 = 0.6429
        self.assertAlmostEqual(laplace_smoothed_medal_rate(2, 2, prior_rate=0.5, smoothing_n=5), 0.6429, places=4)

        records = [
            {"task_signature": "tabular/acc/xs/narrow/false", "specialists_tried": ["mlexpert", "autokaggle"], "winner": "mlexpert"},
            {"task_signature": "tabular/acc/xs/narrow/false", "specialists_tried": ["mlexpert", "autokaggle"], "winner": "mlexpert"},
            {"task_signature": "tabular/acc/xs/narrow/false", "specialists_tried": ["mlexpert", "autokaggle"], "winner": "mlexpert"},
            {"task_signature": "cv/auc/lg/wide/false", "specialists_tried": ["mlevolve"], "winner": None},
        ]
        report = run_meta_evaluator(records, smoothing_n=5)
        self.assertEqual(report["topSpecialistOverall"]["repo"], "mlexpert")
        self.assertIn("autokaggle", report["deprecationFlags"])
        self.assertIn("cv/auc/lg/wide/false", report["unsolvedSignatures"])
        self.assertGreater(len(report["diffs"]), 0)

    def test_cli_apex_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp) / "memory"
            rec_path = Path(tmp) / "rec.json"
            rec_path.write_text(
                json.dumps({
                    "task_signature": "tabular/accuracy/xs/narrow/false",
                    "specialists_tried": ["mlexpert", "mle_star"],
                    "winner": "mlexpert",
                    "winning_strategy": "Oxide ratios + nested CV",
                    "failed_branches": ["poly deg 3 overfit"],
                    "cv_local": 0.84,
                }),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["apex-memorize", "--input", str(rec_path), "--memory-dir", str(mem_dir)]), 0)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertEqual(main(["apex-meta-eval", "--memory-dir", str(mem_dir)]), 0)
            self.assertEqual(json.loads(buf2.getvalue())["competitionsEvaluated"], 1)
            self.assertTrue((mem_dir / "_router_weights.json").is_file())

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                self.assertEqual(
                    main(["apex-route", "--domain", "tabular", "--metric", "accuracy", "--rows", "214", "--cols", "10", "--memory-dir", str(mem_dir)]),
                    0,
                )
            self.assertEqual(json.loads(buf3.getvalue())["primary"], "mlexpert")


if __name__ == "__main__":
    unittest.main()
