"""L6 Meta-Orchestrator coordinating all 10 specialist pools, Idea Pool, and submission gates."""

from __future__ import annotations

import hashlib
from typing import List, Optional

from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import Clock, SystemClock
from kaggle_agent.l3_strategy.retrieval import rank_bm25
from kaggle_agent.l3_strategy.router import (
    SPECIALIST_MAP,
    SPECIALIST_REGISTRY,
    classify_and_route,
    decide_keep_or_revert,
)
from kaggle_agent.l4_model.config import AgentConfig
from kaggle_agent.l4_model.memory import MetricDirection, Outcome
from kaggle_agent.l4_model.specialists import (
    ApprovalStatus,
    ExperimentGateRecord,
    GateVerdict,
    IdeaEntry,
    RouteDecision,
    RouterWeight,
    TaskModality,
)


class MetaOrchestrator:
    """Four-layer meta-orchestrator: Router -> Specialist Pool -> Shared Memory -> Evolution Loop."""

    def __init__(
        self,
        config: AgentConfig,
        store: MemoryStore,
        clock: Clock | None = None,
        audit: AuditLogger | None = None,
        daily_submission_limit: int = 5,
    ) -> None:
        self._config = config
        self._store = store
        self._clock = clock or SystemClock()
        self._audit = audit
        self._daily_submission_limit = max(1, daily_submission_limit)

    def route(
        self,
        *,
        competition: str,
        modality: TaskModality,
        is_live: bool = False,
        is_cold_start: bool = False,
        is_lite: bool = False,
        data_path: str = "./data/train.csv",
        eval_script: str = "./eval.py",
        submission_file: str = "./submission.csv",
    ) -> RouteDecision:
        """Route a competition using rule priors adjusted by learned router weights."""
        weights = self._store.list_router_weights(modality=modality)
        return classify_and_route(
            competition=competition,
            modality=modality,
            is_live=is_live,
            is_cold_start=is_cold_start,
            is_lite=is_lite,
            learned_weights=weights,
            data_path=data_path,
            eval_script=eval_script,
            submission_file=submission_file,
        )

    def add_idea(
        self,
        *,
        competition: str,
        source_type: str,
        title: str,
        summary: str,
        score_hint: Optional[float] = None,
    ) -> IdeaEntry:
        """Save a CoMind Idea Pool / Report Pool insight."""
        now_iso = self._clock.now_iso()
        seq = len(self._store.list_ideas(limit=100000)) + 1
        seed = f"{seq}:{now_iso}:{competition}:{title}"
        idea_id = f"id_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"
        entry = IdeaEntry(
            idea_id=idea_id,
            competition=competition,
            source_type=source_type,
            title=title,
            summary=summary,
            score_hint=score_hint,
            adopted=False,
            created_at=now_iso,
        )
        self._store.save_idea(entry)
        return entry

    def search_ideas(
        self,
        query: str,
        competition: Optional[str] = None,
        limit: int = 6,
    ) -> List[IdeaEntry]:
        """Retrieve relevant Idea Pool entries offline using BM25."""
        items = self._store.list_ideas(competition=competition, limit=200)
        return rank_bm25(
            query=query,
            items=items,
            text_fn=lambda i: f"{i.source_type} {i.title} {i.summary}",
            limit=limit,
            boost_fn=lambda i: (i.score_hint or 0.0) * 0.1,
        )

    def propose_gate(
        self,
        *,
        competition: str,
        specialist_id: str,
        metric_before: float,
        metric_after: float,
        direction: MetricDirection = MetricDirection.MAXIMIZE,
        min_delta: float = 0.0,
        leakage_detected: bool = False,
        submission_file: str = "./submission.csv",
        session_id: str = "default",
    ) -> ExperimentGateRecord:
        """Evaluate keep-or-revert and queue KEEP candidates for human submission approval."""
        if specialist_id not in SPECIALIST_MAP:
            raise ValueError(f"Unknown specialist '{specialist_id}'. Valid: {sorted(SPECIALIST_MAP)}")

        verdict, gain, reason = decide_keep_or_revert(
            metric_before=metric_before,
            metric_after=metric_after,
            direction=direction,
            min_delta=min_delta,
            leakage_detected=leakage_detected,
        )
        approval = ApprovalStatus.PENDING if verdict == GateVerdict.KEEP else ApprovalStatus.REJECTED
        now_iso = self._clock.now_iso()
        seq = len(self._store.list_gate_records(limit=100000)) + 1
        gate_seed = f"{seq}:{now_iso}:{competition}:{specialist_id}:{metric_after}"
        gate_id = f"gt_{hashlib.sha256(gate_seed.encode('utf-8')).hexdigest()[:12]}"

        record = ExperimentGateRecord(
            gate_id=gate_id,
            competition=competition,
            specialist_id=specialist_id,
            metric_before=metric_before,
            metric_after=metric_after,
            metric_gain=gain,
            verdict=verdict,
            approval_status=approval,
            submission_file=submission_file,
            reason=reason,
            created_at=now_iso,
        )
        self._store.save_gate_record(record)
        if self._audit is not None:
            self._audit.emit(
                event_type="gate_evaluated",
                session_id=session_id,
                details={
                    "gate_id": gate_id,
                    "specialist_id": specialist_id,
                    "verdict": verdict.value,
                    "approval_status": approval.value,
                    "metric_gain": round(gain, 6),
                },
            )
        return record

    def approve_submission(
        self,
        gate_id: str,
        decision: ApprovalStatus,
        session_id: str = "default",
    ) -> ExperimentGateRecord:
        """Human-in-the-loop submission gate enforcing daily Kaggle quota cap."""
        existing = self._store.get_gate_record(gate_id)
        if existing is None:
            raise KeyError(f"Gate record not found: {gate_id}")
        if decision == ApprovalStatus.APPROVED:
            if existing.verdict != GateVerdict.KEEP:
                raise ValueError(f"Cannot approve REVERTED gate '{gate_id}'")
            day_prefix = self._clock.now_iso()[:10]
            used_today = self._store.count_approved_today(existing.competition, day_prefix)
            if used_today >= self._daily_submission_limit:
                raise ValueError(
                    f"Daily submission limit reached for '{existing.competition}' "
                    f"({used_today}/{self._daily_submission_limit})"
                )
        updated = self._store.set_gate_approval(gate_id, decision)
        assert updated is not None
        if self._audit is not None:
            self._audit.emit(
                event_type="submission_gate_decision",
                session_id=session_id,
                details={"gate_id": gate_id, "decision": decision.value},
            )
        return updated

    def record_specialist_result(
        self,
        *,
        modality: TaskModality,
        specialist_id: str,
        outcome: Outcome,
        tokens_used: int,
    ) -> RouterWeight:
        """Update learned router weights via EMA so future competitions route to winners faster."""
        if specialist_id not in SPECIALIST_MAP:
            raise ValueError(f"Unknown specialist '{specialist_id}'. Valid: {sorted(SPECIALIST_MAP)}")

        now_iso = self._clock.now_iso()
        alpha = self._config.evolution.ema_alpha
        # Positive delta for wins, mild negative for regressions/failures, scaled modestly for stability.
        token_factor = 1.0 if tokens_used <= 10000 else 0.8
        if outcome == Outcome.IMPROVED:
            reward = 0.35 * token_factor
            is_win = 1
        elif outcome == Outcome.SUCCEEDED:
            reward = 0.10 * token_factor
            is_win = 1
        elif outcome == Outcome.REGRESSED:
            reward = -0.15
            is_win = 0
        else:
            reward = -0.25
            is_win = 0

        existing = self._store.get_router_weight(modality, specialist_id)
        if existing is None:
            rw = RouterWeight(
                modality=modality,
                specialist_id=specialist_id,
                weight=round(reward, 4),
                runs=1,
                wins=is_win,
                updated_at=now_iso,
            )
        else:
            new_weight = max(-1.0, min(1.0, (1.0 - alpha) * existing.weight + alpha * reward))
            rw = RouterWeight(
                modality=modality,
                specialist_id=specialist_id,
                weight=round(new_weight, 4),
                runs=existing.runs + 1,
                wins=existing.wins + is_win,
                updated_at=now_iso,
            )
        self._store.upsert_router_weight(rw)
        return rw

    def portfolio_report(self) -> dict:
        """Return unified overview of all 10 specialists, learned weights, ideas, and gates."""
        return {
            "specialistCount": len(SPECIALIST_REGISTRY),
            "specialists": [s.to_dict() for s in SPECIALIST_REGISTRY],
            "routerWeights": [w.to_dict() for w in self._store.list_router_weights()],
            "ideaPoolCount": len(self._store.list_ideas(limit=1000)),
            "gateRecordCount": len(self._store.list_gate_records(limit=1000)),
            "dailySubmissionLimit": self._daily_submission_limit,
        }
