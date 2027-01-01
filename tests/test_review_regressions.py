"""Regression tests covering every P0/P1 finding from the v0.4.0 technical review."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import FixedClock
from kaggle_agent.l2_adapter.dataset import profile_csv, validate_submission
from kaggle_agent.l2_adapter.tokenizer import ConservativeEstimator
from kaggle_agent.l3_strategy.apex import route_apex
from kaggle_agent.l3_strategy.reflection import categorize_error
from kaggle_agent.l3_strategy.retrieval import rank_bm25
from kaggle_agent.l4_model.config import AgentConfig, EvolutionConfig
from kaggle_agent.l4_model.memory import Episode, ErrorCategory, MetricDirection, Outcome, StrategyStatus
from kaggle_agent.l4_model.specialists import ApprovalStatus
from kaggle_agent.l5_policy.evolution import compute_episode_efficiency, update_strategy_stats
from kaggle_agent.l6_guard.orchestrator import MetaOrchestrator
from kaggle_agent.l6_guard.self_improve import SelfImprovementEngine
from kaggle_agent.l7_surface.cli import main


class TestReviewRegressions(unittest.TestCase):
    def test_b4_b5_deep_redaction_and_hmac_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "audit.jsonl"
            logger = AuditLogger(p, clock=FixedClock())
            rec = logger.emit(
                "test_event",
                "s1",
                {
                    "config": {"api_key": "SUPERSECRET"},
                    "auth_token": "tok123",
                    "note": "leaked sk-1234567890abcdef token",
                },
            )
            raw = json.dumps(rec)
            self.assertNotIn("SUPERSECRET", raw)
            self.assertNotIn("tok123", raw)
            self.assertNotIn("sk-1234567890abcdef", raw)
            self.assertTrue(logger.verify_chain()["valid"])

            # Tamper with file and verify detection
            p.write_text(p.read_text(encoding="utf-8").replace("test_event", "tampered"), encoding="utf-8")
            self.assertFalse(logger.verify_chain()["valid"])

    def test_b1_persistent_session_ledger_across_cli_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "KAGGLE_AGENT_DB_PATH": str(Path(tmp) / "mem.sqlite3"),
                "KAGGLE_AGENT_AUDIT_PATH": str(Path(tmp) / "audit.jsonl"),
                "KAGGLE_AGENT_SESSION_LIMIT": "2000",
            }
            ctx = Path(tmp) / "ctx.json"
            ctx.write_text(
                json.dumps({"messages": [{"id": "m1", "role": "user", "content": "hello world " * 40}]}),
                encoding="utf-8",
            )
            b1 = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(b1):
                self.assertEqual(main(["check", "--input", str(ctx), "--session-id", "ses1"]), 0)
            rem1 = json.loads(b1.getvalue())["budget"]["sessionRemaining"]

            b2 = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(b2):
                self.assertEqual(main(["check", "--input", str(ctx), "--session-id", "ses1"]), 0)
            rem2 = json.loads(b2.getvalue())["budget"]["sessionRemaining"]
            self.assertLess(rem2, rem1)

    def test_b2_approval_quota_uses_approved_at_and_is_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            cfg = AgentConfig(db_path=str(db))
            with MemoryStore(db) as store:
                # Gate created yesterday, approved today
                o_yest = MetaOrchestrator(cfg, store, clock=FixedClock("2026-12-30T12:00:00Z"), daily_submission_limit=1)
                g1 = o_yest.propose_gate(competition="c", specialist_id="mlevolve", metric_before=0.7, metric_after=0.8)

                o_today = MetaOrchestrator(cfg, store, clock=FixedClock("2026-12-31T12:00:00Z"), daily_submission_limit=1)
                g2 = o_today.propose_gate(competition="c", specialist_id="loongflow", metric_before=0.8, metric_after=0.85)
                o_today.approve_submission(g1.gate_id, ApprovalStatus.APPROVED, confirm_code=store.get_gate_challenge(g1.gate_id))
                # Cannot flip terminal gate
                with self.assertRaises(ValueError):
                    o_today.approve_submission(g1.gate_id, ApprovalStatus.REJECTED)
                # Second approval on same day blocked by quota=1
                with self.assertRaises(ValueError):
                    o_today.approve_submission(g2.gate_id, ApprovalStatus.APPROVED, confirm_code=store.get_gate_challenge(g2.gate_id))

    def test_b8_b9_csv_profiler_and_submission_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "big.csv"
            big_text = "x" * 200_000
            lines = ["id,text,target"] + [f"{i},ok,{i % 60}" for i in range(100)] + [f"999,{big_text},1"]
            csv_p.write_text("\n".join(lines), encoding="utf-8")
            prof = profile_csv(csv_p, target_column="target", max_rows=101, max_target_buckets=50)
            self.assertEqual(sum(prof.target_distribution.values()), 101)
            self.assertIn("__other__", prof.target_distribution)

            # Submission validation (C3)
            test_p = Path(tmp) / "test.csv"
            test_p.write_text("id,x\n1,10\n2,20\n", encoding="utf-8")
            sub_ok = Path(tmp) / "sub_ok.csv"
            sub_ok.write_text("id,target\n1,0.2\n2,0.8\n", encoding="utf-8")
            self.assertTrue(validate_submission(sub_ok, test_p, "id", "target", prob_bounds=True)["valid"])

            sub_bad = Path(tmp) / "sub_bad.csv"
            sub_bad.write_text("id,target\n1,NaN\n2,1.5\n", encoding="utf-8")
            res = validate_submission(sub_bad, test_p, "id", "target", prob_bounds=True)
            self.assertFalse(res["valid"])
            self.assertGreaterEqual(len(res["errors"]), 2)

    def test_b10_b12_b13_b14_s1_s3_reflection_lessons_and_ranking(self) -> None:
        # B10: word boundaries & exit codes
        self.assertEqual(categorize_error("CUDA inference failed"), ErrorCategory.OTHER)
        self.assertEqual(categorize_error("KeyError: 'features'"), ErrorCategory.MISSING_COLUMN)
        self.assertEqual(categorize_error("", exit_code=137), ErrorCategory.MEMORY)
        self.assertEqual(categorize_error("", exit_code=124), ErrorCategory.TIMEOUT)

        # S1: expensive failure strictly worse than cheap failure
        ep_cheap = Episode("a", "c", "t", "s", "d", "s", "h", "acc", MetricDirection.MAXIMIZE, 0.7, 0.7, 100, 1, Outcome.FAILED, ErrorCategory.OTHER, "err", "2026-01-01T00:00:00Z")
        ep_exp = Episode("b", "c", "t", "s", "d", "s", "h", "acc", MetricDirection.MAXIMIZE, 0.7, 0.7, 50000, 1, Outcome.FAILED, ErrorCategory.OTHER, "err", "2026-01-01T00:00:00Z")
        self.assertLess(compute_episode_efficiency(ep_exp), compute_episode_efficiency(ep_cheap))

        # S3: zero-gain SUCCEEDED does not promote
        cfg_ev = EvolutionConfig(min_promotion_runs=2)
        ep_suc = Episode("c", "c", "t", "s", "d", "s", "h", "acc", MetricDirection.MAXIMIZE, 0.7, 0.7, 500, 1, Outcome.SUCCEEDED, ErrorCategory.NONE, "", "2026-01-01T00:00:00Z")
        st = update_strategy_stats(update_strategy_stats(None, ep_suc, cfg_ev, "t1"), ep_suc, cfg_ev, "t2")
        self.assertNotEqual(st.status, StrategyStatus.PROMOTED)

        # B14: zero-match item cannot beat lexical match
        items = [("match", "oxide ratio features", 0.0), ("nomatch", "unrelated text", 10.0)]
        ranked = rank_bm25("oxide ratio", items, lambda x: x[1], limit=1, boost_fn=lambda x: x[2])
        self.assertEqual(ranked[0][0], "match")

        # B12 + B13: separate POS/NEG lessons + idempotency
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with MemoryStore(db) as store:
                eng = SelfImprovementEngine(AgentConfig(db_path=str(db)), store, clock=FixedClock())
                r1 = eng.record_episode(
                    competition="c", task_type="fe", strategy_name="ratios", task_description="d",
                    code_summary="s", metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=1000,
                    idempotency_key="idem-1",
                )
                r2 = eng.record_episode(
                    competition="c", task_type="fe", strategy_name="ratios", task_description="d",
                    code_summary="s", metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=1000,
                    idempotency_key="idem-1",
                )
                self.assertTrue(r2.deduplicated)
                self.assertEqual(r1.episode.episode_id, r2.episode.episode_id)
                eng.record_episode(
                    competition="c", task_type="fe", strategy_name="ratios", task_description="d",
                    code_summary="s", metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.8, metric_after=0.75, outcome=Outcome.REGRESSED, tokens_used=1000,
                )
                self.assertEqual(store.count_lessons(), 2)

    def test_r3_and_b6_class_weighted_estimator(self) -> None:
        # R3: CV task with 5k rows on CPU should NOT force mlexpert tabular model
        r_cv = route_apex(domain="cv", metric="auc", n_rows=5000, n_cols=10, has_gpu=False, budget_hours=6.0)
        self.assertEqual(r_cv["primary"], "mlevolve")

        # B6: digits & CJK weighted substantially higher than Latin
        est = ConservativeEstimator()
        self.assertGreater(est.count("1234567890" * 10), est.count("abcdefghij" * 10))
        self.assertGreater(est.count("你好世界测试" * 5), est.count("hello world" * 2))

    def test_v051_n1_n2_n3_n4_g1_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "KAGGLE_AGENT_DB_PATH": str(Path(tmp) / "mem.sqlite3"),
                "KAGGLE_AGENT_AUDIT_PATH": str(Path(tmp) / "audit.jsonl"),
                "KAGGLE_AGENT_SESSION_LIMIT": "5000",
            }
            # N3: audit log preserves numeric tokens_before / tokens_after / tokens_used
            aud = AuditLogger(env["KAGGLE_AGENT_AUDIT_PATH"], clock=FixedClock())
            ev = aud.emit("guard_allowed", "s1", {"tokens_before": 120, "tokens_after": 100, "tokens_used": 50, "api_key": "secret"})
            self.assertEqual(ev["details"]["tokens_before"], 120)
            self.assertEqual(ev["details"]["tokens_after"], 100)
            self.assertEqual(ev["details"]["tokens_used"], 50)
            self.assertEqual(ev["details"]["api_key"], "[REDACTED]")

            # Finding B / N4: session-reset clears usage without touching memory tables
            with MemoryStore(env["KAGGLE_AGENT_DB_PATH"]) as store:
                store.add_session_used("default", "sesX", 4999, "2027-01-01T00:00:00Z")
                eng = SelfImprovementEngine(AgentConfig(db_path=env["KAGGLE_AGENT_DB_PATH"]), store, clock=FixedClock())
                eng.record_episode(
                    competition="c", task_type="model_diversity", strategy_name="catboost",
                    task_description="train catboost", code_summary="5-fold catboost",
                    metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=500,
                )
                # N1: task_type pushed into FTS query finds model_diversity even with many feature_eng episodes
                for i in range(60):
                    eng.record_episode(
                        competition="c", task_type="feature_eng", strategy_name=f"fe_{i}",
                        task_description="train feature engineering", code_summary=f"fe {i}",
                        metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                        metric_before=0.7, metric_after=0.71, outcome=Outcome.IMPROVED, tokens_used=100,
                    )
                ctx = eng.retrieve_context("train", task_type="model_diversity")
                self.assertGreaterEqual(len(ctx["fewShots"]), 1)
                self.assertEqual(ctx["fewShots"][0]["taskType"], "model_diversity")

                # G1: approve requires confirm_code when challenge exists
                orch = MetaOrchestrator(AgentConfig(db_path=env["KAGGLE_AGENT_DB_PATH"]), store, clock=FixedClock())
                g = orch.propose_gate(competition="c", specialist_id="mlevolve", metric_before=0.7, metric_after=0.8)
                with self.assertRaises(ValueError):
                    orch.approve_submission(g.gate_id, ApprovalStatus.APPROVED)

            buf = io.StringIO()
            with patch.dict(os.environ, env, clear=False), redirect_stdout(buf):
                self.assertEqual(main(["session-reset", "--session-id", "sesX"]), 0)
            with MemoryStore(env["KAGGLE_AGENT_DB_PATH"]) as store:
                self.assertEqual(store.get_session_used("default", "sesX"), 0)
                self.assertEqual(store.count_episodes(), 61)

    def test_v052_n18_n17_n2_finding2_finding3(self) -> None:
        from kaggle_agent.l3_strategy.compaction import compact_messages
        from kaggle_agent.l3_strategy.router import decide_keep_or_revert
        from kaggle_agent.l4_model.messages import ContextMessage, Priority
        from kaggle_agent.l4_model.specialists import GateVerdict

        # N18: oversized latest user turn is head-clipped or rejected, NEVER dropped!
        est = ConservativeEstimator()
        msgs = [
            ContextMessage(id="sys", role="system", content="Rules", priority=Priority.PINNED, pinned=True),
            ContextMessage(id="u_last", role="user", content="IMPORTANT INSTRUCTION " * 250, priority=Priority.NORMAL, turn_index=1),
        ]
        res = compact_messages(msgs, input_budget=250, count_fn=est.count)
        self.assertIn("u_last", [m.id for m in res.messages])

        # N17: camelCase & AWS keys redacted; numeric metrics preserved
        with tempfile.TemporaryDirectory() as tmp:
            aud = AuditLogger(Path(tmp) / "audit.jsonl", clock=FixedClock())
            ev = aud.emit(
                "evt", "s1",
                {
                    "AWS_SECRET_ACCESS_KEY": "aws_super",
                    "accessToken": "acc_super",
                    "clientSecret": "cli_super",
                    "private_key": "priv_super",
                    "tokens_used": 4321,
                },
            )
            self.assertEqual(ev["details"]["AWS_SECRET_ACCESS_KEY"], "[REDACTED]")
            self.assertEqual(ev["details"]["accessToken"], "[REDACTED]")
            self.assertEqual(ev["details"]["clientSecret"], "[REDACTED]")
            self.assertEqual(ev["details"]["private_key"], "[REDACTED]")
            self.assertEqual(ev["details"]["tokens_used"], 4321)

            # N2: partial upgrade backfill when fts_rows < episodes
            db = Path(tmp) / "upg.sqlite3"
            with MemoryStore(db) as store:
                eng = SelfImprovementEngine(AgentConfig(db_path=str(db)), store, clock=FixedClock())
                ep = eng.record_episode(
                    competition="c", task_type="fe", strategy_name="s1", task_description="unique_legacy_tok",
                    code_summary="legacy", metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=100,
                )
                eng.record_episode(
                    competition="c", task_type="fe", strategy_name="s2", task_description="newer_tok",
                    code_summary="newer", metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=100,
                )
                # Simulate v0.5.0 state where first episode is missing from FTS5
                store._conn.execute("DELETE FROM episodes_fts WHERE episode_id = ?", (ep.episode.episode_id,))
                store._conn.commit()
            with MemoryStore(db) as store2:
                found = store2.search_episodes_fts("unique_legacy_tok")
                self.assertEqual(len(found), 1)

        # Finding 2: default min_delta rejects tiny noise
        v_noise, _, _ = decide_keep_or_revert(0.80000, 0.80001)
        self.assertEqual(v_noise, GateVerdict.REVERT)

        # Finding 3: catastrophic token failure clamped to [-50, +50]
        ep_huge = Episode("h", "c", "t", "s", "d", "s", "h", "acc", MetricDirection.MAXIMIZE, 0.7, 0.7, 2_000_000, 1, Outcome.FAILED, ErrorCategory.OTHER, "err", "2027-01-01T00:00:00Z")
        self.assertEqual(compute_episode_efficiency(ep_huge), -50.0)

        # N13: sklearn shape errors
        self.assertEqual(categorize_error("Found array with 0 sample(s)"), ErrorCategory.SHAPE)
        self.assertEqual(categorize_error("shapes (10,3) and (4,2) not aligned"), ErrorCategory.SHAPE)

    def test_v053_m1_m2_m3_empty_msg_contradiction_fts_punct_latin1(self) -> None:
        from kaggle_agent.l3_strategy.compaction import compact_messages
        from kaggle_agent.l4_model.messages import ContextMessage, Priority

        # #3: empty message never raises IndexError during summarization
        est = ConservativeEstimator()
        msgs_empty = [
            ContextMessage(id="sys", role="system", content="Rules", priority=Priority.PINNED, pinned=True),
            ContextMessage(id="e1", role="user", content="", priority=Priority.LOW, turn_index=1),
            ContextMessage(id="e2", role="user", content="   ", priority=Priority.LOW, turn_index=2),
            ContextMessage(id="e3", role="user", content="filler " * 80, priority=Priority.LOW, turn_index=3),
            ContextMessage(id="u_last", role="user", content="Final question", priority=Priority.NORMAL, turn_index=4),
        ]
        res_empty = compact_messages(msgs_empty, input_budget=80, count_fn=est.count)
        self.assertIn("u_last", [m.id for m in res_empty.messages])

        # M3: CJK oversized latest turn clips cleanly with binary search instead of rejecting
        cjk_msgs = [
            ContextMessage(id="sys", role="system", content="Rules", priority=Priority.PINNED, pinned=True),
            ContextMessage(id="cjk", role="user", content="你好世界测试" * 200, priority=Priority.NORMAL, turn_index=1),
        ]
        cjk_res = compact_messages(cjk_msgs, input_budget=180, count_fn=est.count)
        self.assertTrue(cjk_res.fits_budget)
        self.assertIn("cjk", [m.id for m in cjk_res.messages])

        # M2: container & bytes under secret keys redacted; benign strategy_key preserved
        with tempfile.TemporaryDirectory() as tmp:
            aud = AuditLogger(Path(tmp) / "audit.jsonl", clock=FixedClock())
            ev = aud.emit(
                "evt", "s1",
                {
                    "api_key": {"v": "DICT_SECRET"},
                    "tokens": ["AT-1", "AT-2"],
                    "raw_bytes": b"sk-1234567890abcdef",
                    "strategy_key": "lgbm_v1",
                },
            )
            self.assertEqual(ev["details"]["api_key"], "[REDACTED]")
            self.assertEqual(ev["details"]["tokens"], "[REDACTED]")
            self.assertNotIn("sk-1234567890abcdef", ev["details"]["raw_bytes"])
            self.assertEqual(ev["details"]["strategy_key"], "lgbm_v1")

            # #8: late non-UTF-8 byte falls back cleanly
            late = Path(tmp) / "late.csv"
            late.write_bytes(b"id,name\n" + (b"1,ascii\n" * 2000) + b"2,Andr\xe9\n")
            prof = profile_csv(late)
            self.assertEqual(prof.encoding, "latin-1")

            # #4: NA / Infinity / 1e999 rejected
            test_p = Path(tmp) / "test.csv"
            test_p.write_text("id,x\n1,1\n2,2\n3,3\n", encoding="utf-8")
            sub_p = Path(tmp) / "sub.csv"
            sub_p.write_text("id,target\n1,NA\n2,Infinity\n3,1e999\n", encoding="utf-8")
            v = validate_submission(sub_p, test_p, "id", "target")
            self.assertFalse(v["valid"])
            self.assertEqual(v["nullCount"], 3)

            # #2 + #5 + #6: contradiction rejected, FTS punctuation safe, idempotency safe across different strategy
            db = Path(tmp) / "mem.sqlite3"
            with MemoryStore(db) as store:
                eng = SelfImprovementEngine(AgentConfig(db_path=str(db)), store, clock=FixedClock())
                with self.assertRaises(ValueError):
                    eng.record_episode(
                        competition="glass-2026", task_type="fe", strategy_name="bad",
                        task_description="oxide", code_summary="s", metric_name="acc",
                        metric_direction=MetricDirection.MAXIMIZE, metric_before=0.9, metric_after=0.1,
                        outcome=Outcome.IMPROVED, tokens_used=100,
                    )
                r1 = eng.record_episode(
                    competition="glass-2026", task_type="fe", strategy_name="s1",
                    task_description="glass-2026 oxide ratio", code_summary="oxide ratio",
                    metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=100,
                    idempotency_key="k1",
                )
                r2 = eng.record_episode(
                    competition="glass-2026", task_type="fe", strategy_name="different_strategy",
                    task_description="other", code_summary="other",
                    metric_name="acc", metric_direction=MetricDirection.MAXIMIZE,
                    metric_before=0.7, metric_after=0.8, outcome=Outcome.IMPROVED, tokens_used=100,
                    idempotency_key="k1",
                )
                self.assertTrue(r2.deduplicated)
                self.assertEqual(r1.episode.episode_id, r2.episode.episode_id)
                self.assertEqual(len(store.search_episodes_fts("glass-2026 oxide, ratio")), 1)

                # M1: propose_gate default min_delta rejects 1e-5 noise
                orch = MetaOrchestrator(AgentConfig(db_path=str(db)), store, clock=FixedClock())
                g = orch.propose_gate(competition="c", specialist_id="mlevolve", metric_before=0.80000, metric_after=0.80001)
                self.assertEqual(g.verdict.value, "REVERT")

    def test_v054_all_p1_and_p2_audit_fixes(self) -> None:
        from kaggle_agent.l3_strategy.compaction import compact_messages
        from kaggle_agent.l4_model.messages import ContextMessage, Priority

        est = ConservativeEstimator()
        # 2.7 (P1): duplicate ID with PINNED twin NEVER drops pinned message
        dup_msgs = [
            ContextMessage(id="dup", role="system", content="PIN", priority=Priority.PINNED, pinned=True),
            ContextMessage(id="dup", role="system", content="N" * 3000, priority=Priority.NORMAL, turn_index=1),
            ContextMessage(id="u1", role="user", content="go", priority=Priority.NORMAL, turn_index=2),
        ]
        r_dup = compact_messages(dup_msgs, input_budget=200, count_fn=est.count)
        self.assertTrue(any(m.pinned for m in r_dup.messages))

        # 2.8 (P2): repeated latest user turn survives _dedupe
        rep_msgs = [
            ContextMessage(id="u1", role="user", content="continue", priority=Priority.NORMAL, turn_index=0),
            ContextMessage(id="a1", role="assistant", content="filler " * 3000, priority=Priority.NORMAL, turn_index=1),
            ContextMessage(id="u2", role="user", content="continue", priority=Priority.NORMAL, turn_index=2),
        ]
        r_rep = compact_messages(rep_msgs, input_budget=600, count_fn=est.count)
        self.assertTrue(any(m.id == "u2" for m in r_rep.messages) or not r_rep.fits_budget)

        # 2.2b (P2): lone surrogate never raises UnicodeEncodeError
        sur_msgs = [
            ContextMessage(id="a", role="assistant", content="filler " * 2000, turn_index=0),
            ContextMessage(id="u", role="user", content="bad \ud800 text", turn_index=1),
        ]
        self.assertIn("u", compact_messages(sur_msgs, 300, est.count).manifest.kept_ids)

        # 4.3 / 4.4 (P1): NaN / +inf metrics rejected & efficiency safe
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "p1.sqlite3"
            with MemoryStore(db) as store:
                eng = SelfImprovementEngine(AgentConfig(db_path=str(db)), store, clock=FixedClock())
                for bad_val in (float("nan"), float("inf")):
                    with self.assertRaises(ValueError):
                        eng.record_episode(
                            competition="c", task_type="t", strategy_name="s", task_description="d",
                            code_summary="x", metric_name="auc", metric_direction=MetricDirection.MAXIMIZE,
                            metric_before=0.8, metric_after=bad_val, outcome=Outcome.IMPROVED, tokens_used=100,
                        )
                # 5.18 (P1): NULL challenge_code fails closed
                orch = MetaOrchestrator(AgentConfig(db_path=str(db)), store, clock=FixedClock())
                g = orch.propose_gate(competition="c", specialist_id="mlevolve", metric_before=0.8, metric_after=0.9)
                store._conn.execute("UPDATE experiment_gates SET challenge_code=NULL WHERE gate_id=?", (g.gate_id,))
                store._conn.commit()
                with self.assertRaises(ValueError):
                    orch.approve_submission(g.gate_id, ApprovalStatus.APPROVED, confirm_code=None)

            # 5.10 (P1): tail truncation and full wipe detected by .anchor
            aud_path = Path(tmp) / "aud.jsonl"
            aud = AuditLogger(aud_path, clock=FixedClock())
            aud.emit("e1", "s", {"i": 1})
            aud.emit("e2", "s", {"i": 2})
            self.assertTrue(aud.verify_chain()["valid"])
            lines = aud_path.read_text(encoding="utf-8").splitlines()
            aud_path.write_text(lines[0] + "\n", encoding="utf-8")
            self.assertFalse(aud.verify_chain()["valid"])
            aud_path.write_text("", encoding="utf-8")
            self.assertFalse(aud.verify_chain()["valid"])

            # 5.4 / 5.5 (P2): extra patterns and short secret keys redacted
            ev = aud.emit("e3", "s", {"note": "sk_live_ABCDEFGH123456", "pwd": "secret", "cvv": "123"})
            self.assertIn("[REDACTED]", ev["details"]["note"])
            self.assertEqual(ev["details"]["pwd"], "[REDACTED]")
            self.assertEqual(ev["details"]["cvv"], "[REDACTED]")

            # 4.17 / 4.18 (P2): 1e309 rejected in non-prob mode & latin-1 submission supported
            test_p = Path(tmp) / "t.csv"
            test_p.write_text("id,target\n1,0\n2,0\n", encoding="utf-8")
            sub_inf = Path(tmp) / "inf.csv"
            sub_inf.write_text("id,target\n1,1e309\n2,0.5\n", encoding="utf-8")
            self.assertFalse(validate_submission(sub_inf, test_p, "id", "target")["valid"])
            sub_lat = Path(tmp) / "lat.csv"
            sub_lat.write_bytes(b"id,target\n1,caf\xe9\n2,0.5\n")
            self.assertTrue(validate_submission(sub_lat, test_p, "id", "target")["valid"])

    def test_v055_r1_through_r9_regressions(self) -> None:
        import hashlib
        import sqlite3
        import time
        from kaggle_agent.l1_persistence.audit import _redact
        from kaggle_agent.l3_strategy.compaction import compact_messages
        from kaggle_agent.l4_model.messages import ContextMessage, Priority

        est = ConservativeEstimator()

        # Item 6 / R9: _dedupe keeps latest protected user turn at its own position
        r_dup_end = compact_messages(
            [
                ContextMessage(id="u1", role="user", content="continue", turn_index=0),
                ContextMessage(id="a1", role="assistant", content="filler " * 3000, turn_index=1),
                ContextMessage(id="u2", role="user", content="continue", turn_index=2),
            ],
            input_budget=600,
            count_fn=est.count,
        )
        self.assertEqual(r_dup_end.messages[-1].role, "user")
        r_fuzz = compact_messages(
            [
                ContextMessage(id="m9", role="user", content="\u3000", turn_index=9),
                ContextMessage(id="m10", role="user", content="go on", turn_index=10),
                ContextMessage(id="m12", role="assistant", content="go on", turn_index=12),
                ContextMessage(id="u_last", role="user", content="\t\n ", turn_index=13),
                ContextMessage(id="a_last", role="assistant", content="x" * 9000, turn_index=14),
            ],
            input_budget=500,
            count_fn=est.count,
        )
        self.assertTrue(any(m.id == "u_last" for m in r_fuzz.messages))
        # 2.1b: protected latest turn matching a PINNED whitespace turn is kept without altering PINNED
        r_pin_dup = compact_messages(
            [
                ContextMessage(id="m1", role="user", content="\n\n\n", priority=Priority.PINNED, pinned=True, turn_index=0),
                ContextMessage(id="m2", role="assistant", content="x" * 3000, turn_index=1),
                ContextMessage(id="u_last", role="user", content="\n", turn_index=2),
            ],
            input_budget=400,
            count_fn=est.count,
        )
        self.assertIn("m1", [m.id for m in r_pin_dup.messages])
        self.assertIn("u_last", [m.id for m in r_pin_dup.messages])

        with tempfile.TemporaryDirectory() as tmp:
            # R1: legacy log without .anchor stays valid after first v0.5.5 emit
            leg_path = Path(tmp) / "legacy.jsonl"
            al_leg = AuditLogger(leg_path, clock=FixedClock())
            for i in range(4):
                al_leg.emit("e", "s", {"i": i})
            al_leg._anchor_path.unlink()
            self.assertTrue(al_leg.verify_chain()["valid"])
            al_leg.emit("after_upgrade", "s", {"x": 1})
            v_leg = al_leg.verify_chain()
            self.assertTrue(v_leg["valid"])
            self.assertEqual(v_leg["events"], 5)

            # R2: corrupt .anchor fails closed on verify and emit
            al_corrupt = AuditLogger(Path(tmp) / "corrupt.jsonl", clock=FixedClock())
            for i in range(3):
                al_corrupt.emit("e", "s", {"i": i})
            al_corrupt._anchor_path.write_text("{not json", encoding="utf-8")
            self.assertFalse(al_corrupt.verify_chain()["valid"])
            with self.assertRaises(RuntimeError):
                al_corrupt.emit("blocked", "s", {"i": 4})
            al_corrupt._path.unlink()
            self.assertFalse(al_corrupt.verify_chain()["valid"])

            # R6: full PEM body redacted under benign key
            pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7secretbody99\n-----END RSA PRIVATE KEY-----"
            self.assertNotIn("secretbody99", json.dumps(_redact({"cert": pem})))

            # R7: benign fields preserved; required short secret keys redacted
            benign = {"author": "jane", "pinned": "yes", "passenger_count": "5", "mapping": "a->b", "bypass": "off", "shipping": "free"}
            red_b = _redact(benign)
            for k, v in benign.items():
                self.assertEqual(red_b[k], v)
            for k in ("pwd", "pass", "auth", "cvv", "pin", "ssn", "signature"):
                self.assertEqual(_redact({k: "hunter2"})[k], "[REDACTED]")

            # R3: 3k-episode DB reopens fast without O(N*M) scan
            fts_db = Path(tmp) / "fts3k.sqlite3"
            with MemoryStore(fts_db) as st:
                st._conn.executemany(
                    "INSERT INTO episodes VALUES (" + ",".join("?" * 19) + ")",
                    [
                        (f"e{i}", "c", "t", "s", "d", "x", "h", "auc", "MAXIMIZE", None, None, None, 1, 1, "SUCCEEDED", "NONE", "", None, "now")
                        for i in range(3000)
                    ],
                )
                st._conn.commit()
            with MemoryStore(fts_db):
                pass
            t0 = time.monotonic()
            with MemoryStore(fts_db):
                pass
            self.assertLess(time.monotonic() - t0, 1.0)

            # R4 & R5: v0.5.3 DB with legacy ':' lesson ID deduplicates replay & extends accumulated evidence
            legacy_id = "ls_" + hashlib.sha256(b"t:s:NONE:POS").hexdigest()[:12]
            v53_db = Path(tmp) / "v53.sqlite3"
            conn = sqlite3.connect(v53_db)
            conn.executescript(
                """
                CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, competition TEXT NOT NULL, task_type TEXT NOT NULL, strategy_name TEXT NOT NULL,
                    task_description TEXT NOT NULL, code_summary TEXT NOT NULL, code_hash TEXT NOT NULL, metric_name TEXT NOT NULL,
                    metric_direction TEXT NOT NULL, metric_before REAL, metric_after REAL, metric_std REAL,
                    tokens_used INTEGER NOT NULL, iterations_to_pass INTEGER NOT NULL, outcome TEXT NOT NULL, error_category TEXT NOT NULL,
                    error_message TEXT NOT NULL, idempotency_key TEXT, created_at TEXT NOT NULL);
                CREATE TABLE lessons (lesson_id TEXT PRIMARY KEY, scope TEXT NOT NULL, task_type TEXT NOT NULL, error_category TEXT NOT NULL,
                    strategy_name TEXT NOT NULL, rule_text TEXT NOT NULL, confidence REAL NOT NULL, evidence_count INTEGER NOT NULL,
                    positive_count INTEGER NOT NULL, negative_count INTEGER NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE strategy_stats (task_type TEXT NOT NULL, strategy_name TEXT NOT NULL, runs INTEGER NOT NULL, successes INTEGER NOT NULL,
                    improvements INTEGER NOT NULL, failures INTEGER NOT NULL, ema_efficiency REAL NOT NULL, avg_tokens REAL NOT NULL,
                    avg_iterations REAL NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (task_type, strategy_name));
                PRAGMA user_version = 2;
                """
            )
            conn.execute("INSERT INTO episodes VALUES ('ep_old','c','t','s','d','x','h','auc','MAXIMIZE',NULL,NULL,NULL,100,1,'SUCCEEDED','NONE','','run-42','2026-12-01T00:00:00Z')")
            conn.execute("INSERT INTO lessons VALUES (?, 'global','t','NONE','s','legacy rule',0.6,3,3,0,'CANDIDATE','2026-12-01T00:00:00Z')", (legacy_id,))
            conn.execute("INSERT INTO strategy_stats VALUES ('t','s',3,3,0,0,0.5,100.0,1.0,'CANDIDATE','2026-12-01T00:00:00Z')")
            conn.commit()
            conn.close()

            with MemoryStore(v53_db) as st:
                eng = SelfImprovementEngine(AgentConfig(), st, clock=FixedClock())
                rep = eng.record_episode(
                    competition="c", task_type="t", strategy_name="s", task_description="d", code_summary="x",
                    metric_name="auc", metric_direction=MetricDirection.MAXIMIZE, outcome=Outcome.SUCCEEDED,
                    tokens_used=5, idempotency_key="run-42",
                )
                self.assertTrue(rep.deduplicated)
                self.assertEqual(rep.episode.episode_id, "ep_old")
                nxt = eng.record_episode(
                    competition="c", task_type="t", strategy_name="s", task_description="d", code_summary="x",
                    metric_name="auc", metric_direction=MetricDirection.MAXIMIZE, outcome=Outcome.SUCCEEDED,
                    tokens_used=5,
                )
                self.assertEqual(st.count_lessons(), 1)
                self.assertEqual((nxt.lesson.lesson_id, nxt.lesson.evidence_count), (legacy_id, 4))

            # R8: failed direct save_episode rolls back so next atomic() works
            sib_db = Path(tmp) / "sib.sqlite3"
            with MemoryStore(sib_db) as st:
                ep1 = Episode("e1", "c", "t", "s", "d", "x", "h", "auc", MetricDirection.MAXIMIZE, None, None, 10, 1, Outcome.SUCCEEDED, ErrorCategory.NONE, "", "now")
                ep2 = Episode("e2", "c", "t", "s", "d", "x", "h", "auc", MetricDirection.MAXIMIZE, None, None, 10, 1, Outcome.SUCCEEDED, ErrorCategory.NONE, "", "now")
                st.save_episode(ep1, idempotency_key="K")
                with self.assertRaises(sqlite3.IntegrityError):
                    st.save_episode(ep2, idempotency_key="K")
                self.assertFalse(st._conn.in_transaction)
                with st.atomic():
                    pass


if __name__ == "__main__":
    unittest.main()
