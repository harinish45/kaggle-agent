"""Unit tests for lifted specialist algorithms: MLEvolve MCGS, LoongFlow PES, and Task Factory."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kaggle_agent.l3_strategy.factory import (
    AUTOKAGGLE_PHASES,
    build_cold_start_queries,
    build_task_factory_spec,
    domain_priors,
)
from kaggle_agent.l3_strategy.mcgs import (
    MCGSNode,
    is_branch_stagnant,
    is_globally_stagnant,
    piecewise_decay_c,
    select_top_k_diverse,
    should_trigger_branch_fusion,
)
from kaggle_agent.l3_strategy.pes import (
    adaptive_temperature,
    boltzmann_probabilities,
    code_diversity,
)
from kaggle_agent.l4_model.specialists import TaskModality
from kaggle_agent.l7_surface.cli import main


class TestLiftedEngines(unittest.TestCase):
    def test_mlevolve_mcgs_primitives(self) -> None:
        self.assertEqual(piecewise_decay_c(5, initial_c=1.414, t1=10), 1.414)
        self.assertLess(piecewise_decay_c(40, initial_c=1.414, t1=10, t2=50, alpha=0.02, lower_bound=0.7), 1.414)
        self.assertEqual(piecewise_decay_c(100, initial_c=1.414, t1=10, t2=50, lower_bound=0.7), 0.7)

        unvisited = MCGSNode(node_id="u", branch_id=1, stage="draft", metric=None, visits=0)
        self.assertEqual(unvisited.uct_value(parent_visits=10), float("inf"))
        visited = MCGSNode(node_id="v", branch_id=1, stage="improve", metric=0.82, visits=2, total_reward=1.6, alpha=3, beta=1)
        self.assertAlmostEqual(visited.p_mean(), 0.75)
        self.assertGreater(visited.uct_value(parent_visits=10), 0.8)

        nodes = [
            MCGSNode(node_id="a1", branch_id=1, stage="draft", metric=0.90),
            MCGSNode(node_id="a2", branch_id=1, stage="improve", metric=0.89),
            MCGSNode(node_id="b1", branch_id=2, stage="draft", metric=0.85),
            MCGSNode(node_id="c1", branch_id=3, stage="improve", metric=0.84),
            MCGSNode(node_id="d1", branch_id=2, stage="improve", metric=0.83),
            MCGSNode(node_id="e1", branch_id=3, stage="improve", metric=0.82),
            MCGSNode(node_id="f1", branch_id=1, stage="improve", metric=0.81),
        ]
        top_diverse = select_top_k_diverse(nodes, k=3, max_from_same_branch=1, maximize=True)
        self.assertEqual([n.node_id for n in top_diverse], ["a1", "b1", "c1"])
        self.assertTrue(is_branch_stagnant(nodes, branch_id=1, threshold=2, maximize=True))
        self.assertTrue(is_globally_stagnant(nodes, window_size=4, maximize=True))
        self.assertTrue(
            should_trigger_branch_fusion(
                nodes, elapsed_ratio=0.5, fusion_count=0, min_branches=2, stagnation_window=4
            )
        )

    def test_loongflow_pes_primitives(self) -> None:
        self.assertEqual(code_diversity(["abc", "abc"]), 0.0)
        div = code_diversity(["def f(x):\n    return x+1", "class Model:\n    pass\n    # xyz"])
        self.assertGreater(div, 0.3)
        temp_low = adaptive_temperature(1.0, diversity=0.0)
        temp_high = adaptive_temperature(1.0, diversity=1.0)
        self.assertLess(temp_low, temp_high)
        probs = boltzmann_probabilities([1.0, 2.0, 3.0], temperature=1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=4)
        self.assertGreater(probs[2], probs[0])

    def test_factory_autokaggle_mlestar_priors(self) -> None:
        self.assertEqual(len(AUTOKAGGLE_PHASES), 6)
        self.assertGreaterEqual(len(build_cold_start_queries("glass-2026", TaskModality.TABULAR, "accuracy")), 4)
        self.assertGreaterEqual(len(domain_priors(TaskModality.TABULAR)), 3)
        spec = build_task_factory_spec(
            competition="glass-2026",
            modality=TaskModality.TABULAR,
            metric="accuracy",
            direction="maximize",
            data_path="./data/train.csv",
            target_column="Type",
            submission_file="./submission.csv",
        )
        self.assertEqual(spec["competition"], "glass-2026")
        self.assertEqual(len(spec["phases"]), 6)

    def test_cli_factory_mcgs_pes_sync_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nodes_path = Path(tmp) / "nodes.json"
            nodes_path.write_text(
                json.dumps([
                    {"node_id": "n1", "branch_id": 1, "metric": 0.85, "visits": 2, "total_reward": 1.7},
                    {"node_id": "n2", "branch_id": 2, "metric": 0.81, "visits": 1, "total_reward": 0.81},
                ]),
                encoding="utf-8",
            )
            cands_path = Path(tmp) / "cands.json"
            cands_path.write_text(
                json.dumps([
                    {"id": "c1", "score": 0.78, "code": "import lightgbm"},
                    {"id": "c2", "score": 0.84, "code": "import catboost\n# tuned"},
                ]),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["mcgs-eval", "--nodes", str(nodes_path)]), 0)
            self.assertEqual(len(json.loads(buf.getvalue())["topK"]), 2)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertEqual(main(["pes-select", "--candidates", str(cands_path)]), 0)
            self.assertEqual(len(json.loads(buf2.getvalue())["candidates"]), 2)

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                self.assertEqual(main(["sync-specialists", "--dry-run"]), 0)
            self.assertEqual(len(json.loads(buf3.getvalue())["results"]), 10)


if __name__ == "__main__":
    unittest.main()
