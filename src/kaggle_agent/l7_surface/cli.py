"""Thin CLI composition root for kaggle-agent (v0.5.0)."""

from __future__ import annotations

import argparse
import importlib.resources as pkg_resources
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from kaggle_agent import __version__
from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import SystemClock
from kaggle_agent.l2_adapter.dataset import profile_csv, validate_submission
from kaggle_agent.l3_strategy.apex import (
    build_task_signature,
    route_apex,
    run_meta_evaluator,
    should_kill_primary,
)
from kaggle_agent.l3_strategy.factory import build_task_factory_spec
from kaggle_agent.l3_strategy.mcgs import (
    MCGSNode,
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
from kaggle_agent.l3_strategy.reflection import categorize_error
from kaggle_agent.l3_strategy.router import SPECIALIST_REGISTRY
from kaggle_agent.l4_model.config import (
    AgentConfig,
    EvolutionConfig,
    ModelSpec,
    TokenGuardConfig,
)
from kaggle_agent.l4_model.errors import ExitCode
from kaggle_agent.l4_model.memory import MetricDirection, Outcome
from kaggle_agent.l4_model.messages import ContextMessage, GuardDecision, Priority
from kaggle_agent.l4_model.specialists import ApprovalStatus, TaskModality
from kaggle_agent.l6_guard.master import MasterEngine
from kaggle_agent.l6_guard.orchestrator import MetaOrchestrator
from kaggle_agent.l6_guard.preflight import PreflightGuard
from kaggle_agent.l6_guard.self_improve import SelfImprovementEngine


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_packaged_defaults() -> Dict[str, Any]:
    try:
        res = pkg_resources.files("kaggle_agent").joinpath("defaults.toml")
        with res.open("rb") as handle:
            return tomllib.load(handle)
    except Exception:
        return {}


def load_config(config_path: Optional[str] = None) -> AgentConfig:
    """Merge config: env vars > explicit/cwd TOML > user TOML > packaged defaults.toml."""
    raw = _load_packaged_defaults()
    candidates: List[Path] = [Path.home() / ".config" / "kaggle-agent" / "config.toml"]
    if config_path:
        explicit = Path(config_path)
        if not explicit.is_file():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        candidates.append(explicit)
    else:
        candidates.append(Path.cwd() / "kaggle_agent.toml")

    for cand in candidates:
        if cand.is_file():
            with cand.open("rb") as handle:
                raw = _deep_merge(raw, tomllib.load(handle))

    agent_raw = raw.get("agent", {})
    tg_raw = raw.get("tokenguard", {})
    models_raw = raw.get("models", {})
    default_ctx = int(tg_raw.get("default_context_window", 128000))
    default_res = int(os.getenv("KAGGLE_AGENT_OUTPUT_RESERVE") or tg_raw.get("default_output_reserve", 4096))

    models: Dict[str, ModelSpec] = {}
    for mid, mdata in models_raw.items():
        if isinstance(mdata, dict) and "context_window" in mdata:
            models[mid] = ModelSpec(
                model_id=mid,
                context_window=int(mdata["context_window"]),
                output_reserve=int(mdata.get("output_reserve", default_res)),
            )

    return AgentConfig(
        default_model=os.getenv("KAGGLE_AGENT_MODEL") or str(agent_raw.get("default_model", "claude-sonnet-4")),
        db_path=os.getenv("KAGGLE_AGENT_DB_PATH") or str(agent_raw.get("db_path", ".kaggle-agent/memory.sqlite3")),
        audit_path=os.getenv("KAGGLE_AGENT_AUDIT_PATH") or str(agent_raw.get("audit_path", ".kaggle-agent/audit.jsonl")),
        max_code_iterations=int(agent_raw.get("max_code_iterations", 4)),
        max_session_tokens=int(os.getenv("KAGGLE_AGENT_SESSION_LIMIT") or agent_raw.get("max_session_tokens", 250000)),
        tokenguard=TokenGuardConfig(
            safety_margin_ratio=float(os.getenv("KAGGLE_AGENT_SAFETY_MARGIN") or tg_raw.get("safety_margin_ratio", 0.08)),
            default_output_reserve=default_res,
            default_context_window=default_ctx,
            chars_per_token=float(tg_raw.get("chars_per_token", 3.2)),
            max_tool_output_chars=int(tg_raw.get("max_tool_output_chars", 1200)),
        ),
        evolution=EvolutionConfig(
            min_promotion_runs=int(agent_raw.get("min_promotion_runs", 5)),
            promotion_min_success_rate=float(agent_raw.get("promotion_min_success_rate", 0.65)),
            demotion_max_success_rate=float(agent_raw.get("demotion_max_success_rate", 0.30)),
            ema_alpha=float(agent_raw.get("ema_alpha", 0.35)),
            max_lessons_per_prompt=int(agent_raw.get("max_lessons_per_prompt", 6)),
            max_few_shots_per_prompt=int(agent_raw.get("max_few_shots_per_prompt", 4)),
        ),
        models=models,
    )


def _emit_json(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=False))


def _strict_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
    raise ValueError(f"Expected boolean, got {value!r}")


def _load_messages(input_path: str) -> List[ContextMessage]:
    with Path(input_path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    raw_msgs = data.get("messages", [])
    if not isinstance(raw_msgs, list):
        raise ValueError("'messages' must be a JSON array")
    messages: List[ContextMessage] = []
    for idx, item in enumerate(raw_msgs):
        messages.append(
            ContextMessage(
                id=str(item.get("id", f"msg-{idx}")),
                role=str(item.get("role", "user")),
                content=str(item.get("content", "")),
                priority=Priority(str(item.get("priority", "NORMAL")).upper()),
                turn_index=int(item.get("turn_index", idx)),
                pinned=_strict_bool(item.get("pinned", False)),
            )
        )
    return messages


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaggle-agent",
        description="Self-improving, TokenGuard-enforced Kaggle ML agent CLI.",
    )
    parser.add_argument("--version", action="version", version=f"kaggle-agent {__version__}")
    parser.add_argument("--config", help="Optional path to kaggle_agent.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize local SQLite memory store and audit log.")
    sub.add_parser("verify-audit", help="Verify HMAC integrity and chain linkage of the audit log.")

    p_profile = sub.add_parser("profile", help="Safely profile a local CSV dataset.")
    p_profile.add_argument("--csv", required=True)
    p_profile.add_argument("--target")
    p_profile.add_argument("--max-rows", type=int, default=100000)

    p_val = sub.add_parser("validate-submission", help="Validate Kaggle submission shape, IDs, NaNs, and bounds.")
    p_val.add_argument("--sub", required=True)
    p_val.add_argument("--test", required=True)
    p_val.add_argument("--id", required=True, dest="id_col")
    p_val.add_argument("--target", required=True, dest="target_col")
    p_val.add_argument("--prob-bounds", action="store_true")

    p_run = sub.add_parser("run", help="Execute a local Python script with timeout and exit-code error mapping.")
    p_run.add_argument("--script", required=True)
    p_run.add_argument("--timeout", type=int, default=3600)

    p_plan = sub.add_parser("plan", help="Generate a self-improving Kaggle plan.")
    p_plan.add_argument("--competition", required=True)
    p_plan.add_argument("--metric", required=True)

    p_check = sub.add_parser("check", help="Run TokenGuard offline pre-flight check (persistent session ledger).")
    p_check.add_argument("--input", required=True)
    p_check.add_argument("--model")
    p_check.add_argument("--session-id", default="default")
    p_check.add_argument("--output-file", help="Optional path to write compacted messages JSON.")
    p_check.add_argument("--no-commit", action="store_true", help="Do not charge persistent session ledger.")

    p_usage = sub.add_parser("record-usage", help="Charge actual post-flight input+output tokens to session ledger.")
    p_usage.add_argument("--session-id", default="default")
    p_usage.add_argument("--tokens", type=int, required=True)

    sub.add_parser("sessions", help="List persisted session token usage records.")
    p_sreset = sub.add_parser("session-reset", help="Reset session token usage without deleting memory tables.")
    p_sreset.add_argument("--session-id", help="Reset only this session ID (omit to reset all).")

    p_record = sub.add_parser("record", help="Record an ML episode and evolve strategy weights.")
    p_record.add_argument("--competition", required=True)
    p_record.add_argument("--task-type", required=True)
    p_record.add_argument("--strategy", required=True)
    p_record.add_argument("--task-desc", default="")
    p_record.add_argument("--code-summary", required=True)
    p_record.add_argument("--metric-name", required=True)
    p_record.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    p_record.add_argument("--metric-before", type=float)
    p_record.add_argument("--metric-after", type=float)
    p_record.add_argument("--metric-std", type=float)
    p_record.add_argument("--outcome", choices=["improved", "succeeded", "regressed", "failed"], required=True)
    p_record.add_argument("--tokens-used", type=int, required=True)
    p_record.add_argument("--iterations", type=int, default=1)
    p_record.add_argument("--error", default="")
    p_record.add_argument("--exit-code", type=int)
    p_record.add_argument("--idempotency-key")

    p_enhance = sub.add_parser("enhance", help="Retrieve top lessons & few-shot episodes for a task.")
    p_enhance.add_argument("--query", required=True)
    p_enhance.add_argument("--task-type")

    p_lessons = sub.add_parser("lessons", help="List learned lessons.")
    p_lessons.add_argument("--task-type")

    sub.add_parser("evolve", help="Show strategy promotion/demotion report.")
    sub.add_parser("status", help="Show local memory store summary.")
    sub.add_parser("specialists", help="List all 10 specialist agent modules and licenses.")

    p_route = sub.add_parser("route", help="Route a competition to optimal specialist(s).")
    p_route.add_argument("--competition", required=True)
    p_route.add_argument("--modality", choices=[m.value.lower() for m in TaskModality], required=True)
    p_route.add_argument("--live", action="store_true")
    p_route.add_argument("--cold-start", action="store_true")
    p_route.add_argument("--lite", action="store_true")
    p_route.add_argument("--data-path", default="./data/train.csv")
    p_route.add_argument("--eval-script", default="./eval.py")
    p_route.add_argument("--submission-file", default="./submission.csv")

    p_idea_add = sub.add_parser("idea-add", help="Add an insight to the CoMind Idea Pool.")
    p_idea_add.add_argument("--competition", required=True)
    p_idea_add.add_argument("--source", choices=["notebook", "discussion", "paper", "experiment"], default="notebook")
    p_idea_add.add_argument("--title", required=True)
    p_idea_add.add_argument("--summary", required=True)
    p_idea_add.add_argument("--score-hint", type=float)

    p_ideas = sub.add_parser("ideas", help="Search the CoMind Idea Pool offline via BM25.")
    p_ideas.add_argument("--query", default="")
    p_ideas.add_argument("--competition")

    p_gate = sub.add_parser("gate", help="Run ResearchForge keep-or-revert gate.")
    p_gate.add_argument("--competition", required=True)
    p_gate.add_argument("--specialist", required=True)
    p_gate.add_argument("--metric-before", type=float, required=True)
    p_gate.add_argument("--metric-after", type=float, required=True)
    p_gate.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    p_gate.add_argument("--min-delta", type=float, default=1e-4)
    p_gate.add_argument("--leakage", action="store_true")
    p_gate.add_argument("--submission-file", default="./submission.csv")

    p_approve = sub.add_parser("approve", help="Human-in-the-loop submission approval gate.")
    p_approve.add_argument("--gate-id", required=True)
    p_approve.add_argument("--decision", choices=["approved", "rejected"], required=True)
    p_approve.add_argument("--confirm-code")
    p_approve.add_argument("--approved-by", default="operator")

    p_sr = sub.add_parser("specialist-record", help="Update learned router weights from a specialist run.")
    p_sr.add_argument("--modality", choices=[m.value.lower() for m in TaskModality], required=True)
    p_sr.add_argument("--specialist", required=True)
    p_sr.add_argument("--outcome", choices=["improved", "succeeded", "regressed", "failed"], required=True)
    p_sr.add_argument("--tokens-used", type=int, required=True)

    sub.add_parser("portfolio", help="Show full 10-specialist portfolio, weights, ideas, and gates.")

    p_factory = sub.add_parser("factory", help="Generate MLExpert task spec + AutoKaggle 6-phase plan.")
    p_factory.add_argument("--competition", required=True)
    p_factory.add_argument("--modality", choices=[m.value.lower() for m in TaskModality], required=True)
    p_factory.add_argument("--metric", required=True)
    p_factory.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    p_factory.add_argument("--data-path", default="./data/train.csv")
    p_factory.add_argument("--target", default="target")
    p_factory.add_argument("--submission-file", default="./submission.csv")

    p_mcgs = sub.add_parser("mcgs-eval", help="Run MCGS evaluation (Top-K diverse, decay C, fusion trigger).")
    p_mcgs.add_argument("--nodes", required=True)
    p_mcgs.add_argument("--k", type=int, default=4)
    p_mcgs.add_argument("--max-per-branch", type=int, default=1)
    p_mcgs.add_argument("--step", type=int, default=10)
    p_mcgs.add_argument("--elapsed-ratio", type=float, default=0.5)
    p_mcgs.add_argument("--fusion-count", type=int, default=0)
    p_mcgs.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")

    p_pes = sub.add_parser("pes-select", help="Run LoongFlow PES Boltzmann probabilities.")
    p_pes.add_argument("--candidates", required=True)
    p_pes.add_argument("--temp", type=float, default=1.0)

    p_sync = sub.add_parser("sync-specialists", help="Shallow-clone all 10 upstream specialist repos locally.")
    p_sync.add_argument("--dest", default=".kaggle-agent/specialists")
    p_sync.add_argument("--only")
    p_sync.add_argument("--dry-run", action="store_true")

    p_doc = sub.add_parser("doctor", help="Verify local installation status of all 10 specialist repos.")
    p_doc.add_argument("--specialists-dir", default=".kaggle-agent/specialists")

    p_master = sub.add_parser("master", help="Run unified 10-specialist MasterEngine pipeline under TokenGuard.")
    p_master.add_argument("--competition", required=True)
    p_master.add_argument("--modality", choices=[m.value.lower() for m in TaskModality], required=True)
    p_master.add_argument("--metric", required=True)
    p_master.add_argument("--direction", choices=["maximize", "minimize"], default="maximize")
    p_master.add_argument("--csv")
    p_master.add_argument("--target", default="target")
    p_master.add_argument("--submission-file", default="./submission.csv")
    p_master.add_argument("--live", action="store_true")
    p_master.add_argument("--cold-start", action="store_true")
    p_master.add_argument("--lite", action="store_true")
    p_master.add_argument("--model")
    p_master.add_argument("--session-id", default="master")
    p_master.add_argument("--specialists-dir", default=".kaggle-agent/specialists")

    p_ar = sub.add_parser("apex-route", help="ROUTER-10 strict JSON routing decision.")
    p_ar.add_argument("--domain", required=True)
    p_ar.add_argument("--metric", required=True)
    p_ar.add_argument("--rows", type=int, required=True)
    p_ar.add_argument("--cols", type=int, required=True)
    p_ar.add_argument("--has-public-nb", action="store_true")
    p_ar.add_argument("--deadline-days", type=float, default=14.0)
    p_ar.add_argument("--has-gpu", action="store_true")
    p_ar.add_argument("--budget-hours", type=float, default=4.0)
    p_ar.add_argument("--memory-dir", default=".apex/memory")

    p_ak = sub.add_parser("apex-kill-check", help="Evaluate APEX-10 40%% kill-switch.")
    p_ak.add_argument("--elapsed-ratio", type=float, required=True)
    p_ak.add_argument("--improving", action="store_true")
    p_ak.add_argument("--threshold", type=float, default=0.40)

    p_am = sub.add_parser("apex-memorize", help="Append an APEX-10 memory record to _history.jsonl.")
    p_am.add_argument("--input", required=True)
    p_am.add_argument("--memory-dir", default=".apex/memory")

    p_ae = sub.add_parser("apex-meta-eval", help="Run META-EVALUATOR (Laplace n=5) across _history.jsonl.")
    p_ae.add_argument("--memory-dir", default=".apex/memory")
    p_ae.add_argument("--smoothing-n", type=int, default=5)
    return parser


def _load_apex_history(mem_dir: Path) -> List[dict]:
    records: List[dict] = []
    hist_file = mem_dir / "_history.jsonl"
    if hist_file.is_file():
        for line in hist_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    if not records and mem_dir.is_dir():
        for p in sorted(mem_dir.glob("*.json")):
            if not p.name.startswith("_"):
                records.append(json.loads(p.read_text(encoding="utf-8")))
    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        audit = AuditLogger(cfg.audit_path)

        # --- Commands that do not need SQLite ---
        if args.command == "verify-audit":
            res = audit.verify_chain()
            _emit_json(res)
            return int(ExitCode.OK if res["valid"] else ExitCode.ERROR)

        if args.command == "profile":
            _emit_json(profile_csv(args.csv, target_column=args.target, max_rows=args.max_rows).to_dict())
            return int(ExitCode.OK)

        if args.command == "validate-submission":
            res = validate_submission(
                sub_path=args.sub,
                test_path=args.test,
                id_column=args.id_col,
                target_column=args.target_col,
                prob_bounds=args.prob_bounds,
            )
            _emit_json(res)
            return int(ExitCode.OK if res["valid"] else ExitCode.ERROR)

        if args.command == "run":
            script = Path(args.script).expanduser().resolve()
            if not script.is_file():
                raise FileNotFoundError(f"Script not found: {script}")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=args.timeout,
                    check=False,
                )
                parsed_metric = None
                for line in reversed(proc.stdout.splitlines()):
                    s = line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        try:
                            obj = json.loads(s)
                            if "metric" in obj:
                                parsed_metric = obj
                                break
                        except json.JSONDecodeError:
                            continue
                err_cat = (
                    categorize_error(proc.stderr, exit_code=proc.returncode)
                    if proc.returncode != 0
                    else categorize_error("")
                )
                _emit_json(
                    {
                        "exitCode": proc.returncode,
                        "errorCategory": err_cat.value,
                        "metricResult": parsed_metric,
                        "stderrTail": proc.stderr[-800:],
                    }
                )
                return int(ExitCode.OK if proc.returncode == 0 else ExitCode.ERROR)
            except subprocess.TimeoutExpired:
                _emit_json({"exitCode": 124, "errorCategory": "TIMEOUT", "metricResult": None})
                return int(ExitCode.ERROR)

        if args.command == "specialists":
            _emit_json({"count": len(SPECIALIST_REGISTRY), "specialists": [s.to_dict() for s in SPECIALIST_REGISTRY]})
            return int(ExitCode.OK)

        if args.command == "factory":
            _emit_json(
                build_task_factory_spec(
                    competition=args.competition,
                    modality=TaskModality(args.modality.upper()),
                    metric=args.metric,
                    direction=args.direction,
                    data_path=args.data_path,
                    target_column=args.target,
                    submission_file=args.submission_file,
                )
            )
            return int(ExitCode.OK)

        if args.command == "mcgs-eval":
            raw_nodes = json.loads(Path(args.nodes).read_text(encoding="utf-8"))
            nodes = [
                MCGSNode(
                    node_id=str(n["node_id"]),
                    branch_id=int(n["branch_id"]),
                    stage=str(n.get("stage", "improve")),
                    metric=float(n["metric"]) if n.get("metric") is not None else None,
                    visits=int(n.get("visits", 0)),
                    total_reward=float(n.get("total_reward", 0.0)),
                    alpha=int(n.get("alpha", 1)),
                    beta=int(n.get("beta", 1)),
                    is_buggy=bool(n.get("is_buggy", False)),
                    code_summary=str(n.get("code_summary", "")),
                )
                for n in raw_nodes
            ]
            maximize = args.direction == "maximize"
            top_k = select_top_k_diverse(nodes, k=args.k, max_from_same_branch=args.max_per_branch, maximize=maximize)
            _emit_json(
                {
                    "explorationC": round(piecewise_decay_c(args.step), 4),
                    "globalStagnant": is_globally_stagnant(nodes, maximize=maximize),
                    "triggerBranchFusion": should_trigger_branch_fusion(
                        nodes, elapsed_ratio=args.elapsed_ratio, fusion_count=args.fusion_count, maximize=maximize
                    ),
                    "topK": [
                        {"nodeId": n.node_id, "branchId": n.branch_id, "metric": n.metric, "pMean": round(n.p_mean(), 4)}
                        for n in top_k
                    ],
                }
            )
            return int(ExitCode.OK)

        if args.command == "pes-select":
            cands = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
            codes = [str(c.get("code", "")) for c in cands]
            scores = [float(c["score"]) for c in cands]
            div = code_diversity(codes)
            temp = adaptive_temperature(args.temp, div)
            probs = boltzmann_probabilities(scores, temperature=temp)
            _emit_json(
                {
                    "diversity": div,
                    "temperature": temp,
                    "candidates": [
                        {"id": str(c.get("id", i)), "score": scores[i], "probability": probs[i]}
                        for i, c in enumerate(cands)
                    ],
                }
            )
            return int(ExitCode.OK)

        if args.command == "sync-specialists":
            dest_root = Path(args.dest)
            selected = [s for s in SPECIALIST_REGISTRY if not args.only or s.specialist_id == args.only]
            if not selected:
                raise ValueError(f"Unknown specialist ID: {args.only}")
            results: List[Dict[str, str]] = []
            any_failed = False
            for spec in selected:
                target_dir = dest_root / spec.specialist_id
                if args.dry_run:
                    results.append({"id": spec.specialist_id, "status": "dry-run", "url": spec.repo_url, "path": str(target_dir)})
                    continue
                if target_dir.exists():
                    results.append({"id": spec.specialist_id, "status": "exists", "path": str(target_dir)})
                    continue
                dest_root.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ)
                env["GIT_TERMINAL_PROMPT"] = "0"
                proc = subprocess.run(
                    ["git", "clone", "--depth", "1", "--filter=blob:none", "--quiet", f"{spec.repo_url}.git", str(target_dir)],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    env=env,
                    check=False,
                )
                if proc.returncode != 0:
                    any_failed = True
                    if target_dir.exists():
                        shutil.rmtree(target_dir, ignore_errors=True)
                    results.append({"id": spec.specialist_id, "status": "failed", "path": str(target_dir)})
                else:
                    results.append({"id": spec.specialist_id, "status": "cloned", "path": str(target_dir)})
            _emit_json({"destination": str(dest_root), "results": results})
            return int(ExitCode.ERROR if any_failed else ExitCode.OK)

        if args.command == "apex-route":
            mem_dir = Path(args.memory_dir)
            weights_file = mem_dir / "_router_weights.json"
            all_weights: Dict[str, Dict[str, float]] = (
                json.loads(weights_file.read_text(encoding="utf-8")) if weights_file.is_file() else {}
            )
            sig = build_task_signature(args.domain, args.metric, args.rows, args.cols, args.has_public_nb)
            history = _load_apex_history(mem_dir)
            prior_winner = None
            for rec in reversed(history):
                if rec.get("task_signature") == sig and rec.get("winner"):
                    prior_winner = str(rec["winner"])
                    break
            _emit_json(
                route_apex(
                    domain=args.domain,
                    metric=args.metric,
                    n_rows=args.rows,
                    n_cols=args.cols,
                    has_public_nb=args.has_public_nb,
                    deadline_days=args.deadline_days,
                    has_gpu=args.has_gpu,
                    budget_hours=args.budget_hours,
                    prior_winner=prior_winner,
                    learned_weights=all_weights.get(sig),
                )
            )
            return int(ExitCode.OK)

        if args.command == "apex-kill-check":
            _emit_json(should_kill_primary(args.elapsed_ratio, args.improving, args.threshold))
            return int(ExitCode.OK)

        if args.command == "apex-memorize":
            mem_dir = Path(args.memory_dir)
            mem_dir.mkdir(parents=True, exist_ok=True)
            rec = json.loads(Path(args.input).read_text(encoding="utf-8"))
            sig = str(rec.get("task_signature", "")).strip()
            if not sig or "\\" in sig or ".." in sig:
                raise ValueError(f"Invalid task_signature: {sig!r}")
            hist_file = mem_dir / "_history.jsonl"
            with hist_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, sort_keys=True) + "\n")
            _emit_json({"appended": str(hist_file), "task_signature": sig})
            return int(ExitCode.OK)

        if args.command == "apex-meta-eval":
            mem_dir = Path(args.memory_dir)
            records = _load_apex_history(mem_dir)
            weights_file = mem_dir / "_router_weights.json"
            prev_weights = json.loads(weights_file.read_text(encoding="utf-8")) if weights_file.is_file() else {}
            report = run_meta_evaluator(records, previous_weights=prev_weights, smoothing_n=args.smoothing_n)
            mem_dir.mkdir(parents=True, exist_ok=True)
            weights_file.write_text(json.dumps(report["weights"], indent=2), encoding="utf-8")
            _emit_json(report)
            return int(ExitCode.OK)

        # --- Commands backed by SQLite MemoryStore ---
        with MemoryStore(cfg.db_path) as store:
            engine = SelfImprovementEngine(cfg, store, audit=audit)
            orchestrator = MetaOrchestrator(cfg, store, audit=audit)

            if args.command == "check":
                messages = _load_messages(args.input)
                guard = PreflightGuard(cfg, store=store, audit=audit)
                result = guard.evaluate(
                    messages=messages,
                    model_id=args.model,
                    session_id=args.session_id,
                    commit_session=not args.no_commit,
                )
                if args.output_file and result.decision != GuardDecision.REJECT:
                    Path(args.output_file).write_text(
                        json.dumps(result.to_dict(include_messages=True), indent=2),
                        encoding="utf-8",
                    )
                    _emit_json(result.to_summary_dict())
                else:
                    _emit_json(result.to_dict(include_messages=not args.output_file))
                return int(ExitCode.BUDGET_REJECTED) if result.decision == GuardDecision.REJECT else int(ExitCode.OK)

            if args.command == "record-usage":
                total = store.add_session_used("default", args.session_id, args.tokens, SystemClock().now_iso())
                _emit_json(
                    {
                        "sessionId": args.session_id,
                        "usedTokens": total,
                        "limitTokens": cfg.max_session_tokens,
                        "remainingTokens": max(0, cfg.max_session_tokens - total),
                    }
                )
                return int(ExitCode.OK)

            if args.command == "sessions":
                _emit_json({"sessions": store.list_sessions(), "limitTokens": cfg.max_session_tokens})
                return int(ExitCode.OK)

            if args.command == "session-reset":
                cleared = store.reset_session_used("default", args.session_id)
                _emit_json({"reset": True, "sessionId": args.session_id or "ALL", "clearedRows": cleared})
                return int(ExitCode.OK)

            if args.command == "doctor":
                _emit_json(MasterEngine(cfg, store, specialists_dir=args.specialists_dir, audit=audit).doctor())
                return int(ExitCode.OK)

            if args.command == "master":
                res = MasterEngine(cfg, store, specialists_dir=args.specialists_dir, audit=audit).run(
                    competition=args.competition,
                    modality=TaskModality(args.modality.upper()),
                    metric=args.metric,
                    direction=args.direction,
                    csv_path=args.csv,
                    target_column=args.target,
                    submission_file=args.submission_file,
                    is_live=args.live,
                    is_cold_start=args.cold_start,
                    is_lite=args.lite,
                    model_id=args.model,
                    session_id=args.session_id,
                )
                _emit_json(res.to_dict())
                return int(ExitCode.BUDGET_REJECTED) if res.decision == GuardDecision.REJECT else int(ExitCode.OK)

            if args.command == "route":
                _emit_json(
                    orchestrator.route(
                        competition=args.competition,
                        modality=TaskModality(args.modality.upper()),
                        is_live=args.live,
                        is_cold_start=args.cold_start,
                        is_lite=args.lite,
                        data_path=args.data_path,
                        eval_script=args.eval_script,
                        submission_file=args.submission_file,
                    ).to_dict()
                )
                return int(ExitCode.OK)

            if args.command == "idea-add":
                _emit_json(
                    orchestrator.add_idea(
                        competition=args.competition,
                        source_type=args.source,
                        title=args.title,
                        summary=args.summary,
                        score_hint=args.score_hint,
                    ).to_dict()
                )
                return int(ExitCode.OK)

            if args.command == "ideas":
                _emit_json({"ideas": [i.to_dict() for i in orchestrator.search_ideas(args.query, args.competition)]})
                return int(ExitCode.OK)

            if args.command == "gate":
                rec = orchestrator.propose_gate(
                    competition=args.competition,
                    specialist_id=args.specialist,
                    metric_before=args.metric_before,
                    metric_after=args.metric_after,
                    direction=MetricDirection(args.direction.upper()),
                    min_delta=args.min_delta,
                    leakage_detected=args.leakage,
                    submission_file=args.submission_file,
                )
                out = rec.to_dict()
                challenge = store.get_gate_challenge(rec.gate_id)
                if challenge:
                    out["confirmCode"] = challenge
                _emit_json(out)
                return int(ExitCode.OK)

            if args.command == "approve":
                _emit_json(
                    orchestrator.approve_submission(
                        gate_id=args.gate_id,
                        decision=ApprovalStatus(args.decision.upper()),
                        confirm_code=args.confirm_code,
                        approved_by=args.approved_by,
                    ).to_dict()
                )
                return int(ExitCode.OK)

            if args.command == "specialist-record":
                _emit_json(
                    orchestrator.record_specialist_result(
                        modality=TaskModality(args.modality.upper()),
                        specialist_id=args.specialist,
                        outcome=Outcome(args.outcome.upper()),
                        tokens_used=args.tokens_used,
                    ).to_dict()
                )
                return int(ExitCode.OK)

            if args.command == "portfolio":
                _emit_json(orchestrator.portfolio_report())
                return int(ExitCode.OK)

            if args.command == "init":
                _emit_json({"status": "initialized", "dbPath": cfg.db_path, "auditPath": cfg.audit_path, "defaultModel": cfg.default_model})
                return int(ExitCode.OK)

            if args.command == "plan":
                tasks = engine.generate_plan(args.competition, args.metric)
                _emit_json({"competition": args.competition, "metric": args.metric, "tasks": [t.to_dict() for t in tasks]})
                return int(ExitCode.OK)

            if args.command == "record":
                _emit_json(
                    engine.record_episode(
                        competition=args.competition,
                        task_type=args.task_type,
                        strategy_name=args.strategy,
                        task_description=args.task_desc or args.code_summary,
                        code_summary=args.code_summary,
                        metric_name=args.metric_name,
                        metric_direction=MetricDirection(args.direction.upper()),
                        outcome=Outcome(args.outcome.upper()),
                        tokens_used=args.tokens_used,
                        iterations_to_pass=args.iterations,
                        metric_before=args.metric_before,
                        metric_after=args.metric_after,
                        metric_std=args.metric_std,
                        error_message=args.error,
                        exit_code=args.exit_code,
                        idempotency_key=args.idempotency_key,
                    ).to_dict()
                )
                return int(ExitCode.OK)

            if args.command == "enhance":
                _emit_json(engine.retrieve_context(args.query, task_type=args.task_type))
                return int(ExitCode.OK)

            if args.command == "lessons":
                lessons = store.list_lessons(task_type=args.task_type)
                _emit_json(
                    {
                        "lessons": [
                            {
                                "lessonId": l.lesson_id,
                                "taskType": l.task_type,
                                "strategy": l.strategy_name,
                                "status": l.status.value,
                                "confidence": l.confidence,
                                "evidenceCount": l.evidence_count,
                                "rule": l.rule_text,
                            }
                            for l in lessons
                        ]
                    }
                )
                return int(ExitCode.OK)

            if args.command == "evolve":
                _emit_json(engine.evolution_report())
                return int(ExitCode.OK)

            if args.command == "status":
                report = engine.evolution_report()
                _emit_json(
                    {
                        "dbPath": cfg.db_path,
                        "episodeCount": store.count_episodes(),
                        "lessonCount": store.count_lessons(),
                        "strategies": report["totalStrategies"],
                        "promoted": report["promotedCount"],
                        "demoted": report["demotedCount"],
                    }
                )
                return int(ExitCode.OK)

        return int(ExitCode.ERROR)
    except Exception as exc:
        _emit_json({"error": {"code": type(exc).__name__, "message": str(exc)}})
        return int(ExitCode.ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
