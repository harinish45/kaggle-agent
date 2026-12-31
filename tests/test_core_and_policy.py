"""Pure unit tests for L4 models/FSM, L5 policy, L3 strategies, and L2 adapters."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaggle_agent.l2_adapter.dataset import profile_csv
from kaggle_agent.l2_adapter.tokenizer import ConservativeEstimator, ResilientTokenizer
from kaggle_agent.l3_strategy.compaction import MARKER_DROPPED, MARKER_SUMMARY, compact_messages
from kaggle_agent.l3_strategy.reflection import categorize_error, extract_lesson_rule
from kaggle_agent.l3_strategy.retrieval import rank_bm25
from kaggle_agent.l4_model.config import EvolutionConfig, ModelSpec, TokenGuardConfig
from kaggle_agent.l4_model.memory import Episode, ErrorCategory, MetricDirection, Outcome, StrategyStatus
from kaggle_agent.l4_model.messages import ContextMessage, Priority
from kaggle_agent.l4_model.workflow import WorkflowState, assert_transition, can_transition
from kaggle_agent.l5_policy.budget import compute_budget_plan
from kaggle_agent.l5_policy.evolution import update_strategy_stats


class _BrokenTokenizer:
    def count(self, text: str) -> int:
        raise RuntimeError("boom")


class TestCoreAndPolicy(unittest.TestCase):
    def test_fsm_transitions(self) -> None:
        self.assertTrue(can_transition(WorkflowState.SCRAPE, WorkflowState.PROFILE))
        self.assertTrue(can_transition(WorkflowState.EXECUTE, WorkflowState.REFLECT))
        self.assertFalse(can_transition(WorkflowState.SUCCEEDED, WorkflowState.CODE))
        with self.assertRaises(ValueError):
            assert_transition(WorkflowState.SCRAPE, WorkflowState.SUBMIT)

    def test_budget_rounds_safety_margin_up(self) -> None:
        model = ModelSpec(model_id="m", context_window=1001, output_reserve=100)
        cfg = TokenGuardConfig(safety_margin_ratio=0.08)
        plan = compute_budget_plan(model, cfg, session_remaining=5000)
        # ceil(1001 * 0.08) = ceil(80.08) = 81
        self.assertEqual(plan.safety_margin, 81)
        self.assertEqual(plan.input_budget, 1001 - 100 - 81)
        self.assertEqual(plan.effective_input_budget, plan.input_budget)

    def test_strategy_promotion_and_demotion(self) -> None:
        cfg = EvolutionConfig(min_promotion_runs=2, promotion_min_success_rate=0.6, demotion_max_success_rate=0.3)
        ep_win = Episode(
            episode_id="e1", competition="c", task_type="feature_eng", strategy_name="ratios",
            task_description="d", code_summary="s", code_hash="h", metric_name="acc",
            metric_direction=MetricDirection.MAXIMIZE, metric_before=0.70, metric_after=0.75,
            tokens_used=1000, iterations_to_pass=1, outcome=Outcome.IMPROVED,
            error_category=ErrorCategory.NONE, error_message="", created_at="2026-01-01T00:00:00Z",
        )
        st1 = update_strategy_stats(None, ep_win, cfg, "2026-01-01T00:00:00Z")
        self.assertEqual(st1.status, StrategyStatus.CANDIDATE)
        st2 = update_strategy_stats(st1, ep_win, cfg, "2026-01-01T00:01:00Z")
        self.assertEqual(st2.status, StrategyStatus.PROMOTED)

        ep_fail = Episode(
            episode_id="e2", competition="c", task_type="feature_eng", strategy_name="bad_poly",
            task_description="d", code_summary="s", code_hash="h", metric_name="acc",
            metric_direction=MetricDirection.MAXIMIZE, metric_before=0.75, metric_after=0.70,
            tokens_used=2000, iterations_to_pass=3, outcome=Outcome.FAILED,
            error_category=ErrorCategory.MEMORY, error_message="MemoryError", created_at="2026-01-01T00:00:00Z",
        )
        bad1 = update_strategy_stats(None, ep_fail, cfg, "2026-01-01T00:00:00Z")
        bad2 = update_strategy_stats(bad1, ep_fail, cfg, "2026-01-01T00:01:00Z")
        self.assertEqual(bad2.status, StrategyStatus.DEMOTED)

    def test_compaction_idempotent_and_preserves_pinned(self) -> None:
        est = ConservativeEstimator(chars_per_token=4.0)
        msgs = [
            ContextMessage(id="pin", role="system", content="Keep all CV folds leak free.", pinned=True, priority=Priority.PINNED),
            ContextMessage(id="dup1", role="user", content="Duplicate note about scaling", priority=Priority.LOW, turn_index=1),
            ContextMessage(id="dup2", role="user", content="Duplicate note about scaling", priority=Priority.LOW, turn_index=2),
            ContextMessage(id="tool", role="tool", content="X" * 2000, priority=Priority.TOOL_OUTPUT, turn_index=3),
            ContextMessage(id="low1", role="user", content="Minor scratch message one", priority=Priority.LOW, turn_index=4),
            ContextMessage(id="low2", role="user", content="Minor scratch message two", priority=Priority.LOW, turn_index=5),
        ]
        res1 = compact_messages(msgs, input_budget=180, count_fn=est.count, max_tool_output_chars=120)
        self.assertTrue(res1.fits_budget)
        self.assertIn("pin", [m.id for m in res1.messages])
        self.assertTrue(
            any(MARKER_SUMMARY in m.content or MARKER_DROPPED in m.content for m in res1.messages)
            or "dedupe" in res1.manifest.strategies_used
        )
        # Idempotency check
        res2 = compact_messages(res1.messages, input_budget=180, count_fn=est.count, max_tool_output_chars=120)
        self.assertEqual([m.content for m in res1.messages], [m.content for m in res2.messages])

    def test_pinned_overflow_fails_closed(self) -> None:
        est = ConservativeEstimator(chars_per_token=1.0)
        msgs = [ContextMessage(id="pin", role="system", content="A" * 500, pinned=True)]
        res = compact_messages(msgs, input_budget=50, count_fn=est.count)
        self.assertFalse(res.fits_budget)
        self.assertIn("pin", [m.id for m in res.messages])

    def test_resilient_tokenizer_fallback(self) -> None:
        reasons: list[str] = []
        tok = ResilientTokenizer(primary=_BrokenTokenizer(), on_fallback=reasons.append)
        count = tok.count("hello world")
        self.assertGreater(count, 0)
        self.assertEqual(tok.fallback_count, 1)
        self.assertEqual(reasons, ["RuntimeError"])

    def test_bm25_and_reflection(self) -> None:
        docs = ["lightgbm oxide ratio features", "catboost text embeddings", "xgboost leakage inside fold"]
        ranked = rank_bm25("oxide ratio", docs, lambda x: x, limit=1)
        self.assertEqual(ranked, ["lightgbm oxide ratio features"])
        self.assertEqual(categorize_error("MemoryError: unable to allocate"), ErrorCategory.MEMORY)
        ep = Episode(
            episode_id="e1", competition="c", task_type="model", strategy_name="lgbm",
            task_description="d", code_summary="s", code_hash="h", metric_name="acc",
            metric_direction=MetricDirection.MAXIMIZE, metric_before=0.7, metric_after=0.7,
            tokens_used=500, iterations_to_pass=1, outcome=Outcome.FAILED,
            error_category=ErrorCategory.MEMORY, error_message="OOM", created_at="2026-01-01T00:00:00Z",
        )
        self.assertIn("float32", extract_lesson_rule(ep).lower())

    def test_profile_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "train.csv"
            csv_path.write_text("id,val,cat,target\n1,10.5,a,0\n2,,b,1\n3,20.0,a,1\n", encoding="utf-8")
            prof = profile_csv(csv_path, target_column="target")
            self.assertEqual(prof.row_count, 3)
            self.assertEqual(prof.column_count, 4)
            self.assertEqual(prof.target_distribution, {"0": 1, "1": 2})


if __name__ == "__main__":
    unittest.main()
