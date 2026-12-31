"""L6 Unified MasterEngine fusing all 10 specialists under strict TokenGuard L1-L7 rules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional

from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.store import MemoryStore
from kaggle_agent.l2_adapter.clock import Clock, SystemClock
from kaggle_agent.l2_adapter.dataset import profile_csv
from kaggle_agent.l2_adapter.specialists_fs import InstalledSpecialist, inspect_all_specialists
from kaggle_agent.l3_strategy.factory import build_task_factory_spec
from kaggle_agent.l3_strategy.mcgs import piecewise_decay_c
from kaggle_agent.l3_strategy.pes import PESPhase
from kaggle_agent.l3_strategy.router import SPECIALIST_REGISTRY
from kaggle_agent.l4_model.config import AgentConfig
from kaggle_agent.l4_model.messages import ContextMessage, GuardDecision, Priority
from kaggle_agent.l4_model.specialists import TaskModality
from kaggle_agent.l6_guard.orchestrator import MetaOrchestrator
from kaggle_agent.l6_guard.preflight import PreflightGuard
from kaggle_agent.l6_guard.self_improve import SelfImprovementEngine


@dataclass(frozen=True)
class MasterRunResult:
    """Unified master-pipeline bundle verified offline by TokenGuard."""

    decision: GuardDecision
    competition: str
    modality: str
    installed_count: int
    total_specialists: int
    primary_specialist: str
    secondary_specialists: tuple[str, ...]
    safety_gate: str
    payload: dict

    def to_dict(self) -> dict:
        return self.payload


class MasterEngine:
    """Combines all 10 local specialists into one TokenGuard-enforced orchestration pipeline."""

    def __init__(
        self,
        config: AgentConfig,
        store: MemoryStore,
        specialists_dir: str = ".kaggle-agent/specialists",
        clock: Clock | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._specialists_dir = specialists_dir
        self._clock = clock or SystemClock()
        self._audit = audit
        self._orchestrator = MetaOrchestrator(config, store, clock=self._clock, audit=audit)
        self._self_improve = SelfImprovementEngine(config, store, clock=self._clock, audit=audit)
        self._guard = PreflightGuard(config, audit=audit)

    def doctor(self) -> dict:
        """Verify local installation status across all 10 specialist repos + memory store."""
        ids = tuple(s.specialist_id for s in SPECIALIST_REGISTRY)
        inspected: List[InstalledSpecialist] = inspect_all_specialists(self._specialists_dir, ids)
        installed_count = sum(1 for item in inspected if item.installed)
        return {
            "specialistsDir": self._specialists_dir,
            "installedCount": installed_count,
            "totalSpecialists": len(inspected),
            "allInstalled": installed_count == len(inspected),
            "specialists": [item.to_dict() for item in inspected],
            "memory": {
                "episodes": len(self._store.list_episodes(limit=10000)),
                "lessons": len(self._store.list_lessons(limit=10000)),
                "ideas": len(self._store.list_ideas(limit=10000)),
                "gates": len(self._store.list_gate_records(limit=10000)),
            },
        }

    def run(
        self,
        *,
        competition: str,
        modality: TaskModality,
        metric: str,
        direction: str = "maximize",
        csv_path: Optional[str] = None,
        target_column: str = "target",
        submission_file: str = "./submission.csv",
        is_live: bool = False,
        is_cold_start: bool = False,
        is_lite: bool = False,
        model_id: Optional[str] = None,
        session_id: str = "master",
    ) -> MasterRunResult:
        """Run the full 10-specialist unified pipeline with offline TokenGuard pre-flight."""
        # 1. Inspect local specialist installations
        ids = tuple(s.specialist_id for s in SPECIALIST_REGISTRY)
        installed = inspect_all_specialists(self._specialists_dir, ids)
        installed_count = sum(1 for i in installed if i.installed)

        # 2. Safe offline CSV profiling (optional)
        data_profile = (
            profile_csv(csv_path, target_column=target_column).to_dict()
            if csv_path
            else None
        )

        # 3. Task factory + AutoKaggle 6-phase + MLE-STAR queries + AutoMLGen priors
        factory_spec = build_task_factory_spec(
            competition=competition,
            modality=modality,
            metric=metric,
            direction=direction,
            data_path=csv_path or "./data/train.csv",
            target_column=target_column,
            submission_file=submission_file,
        )

        # 4. Learned router decision (always attaches ResearchForge safety gate)
        route = self._orchestrator.route(
            competition=competition,
            modality=modality,
            is_live=is_live,
            is_cold_start=is_cold_start,
            is_lite=is_lite,
            data_path=csv_path or "./data/train.csv",
            submission_file=submission_file,
        )

        # 5. Shared memory retrieval: CoMind Idea Pool + self-improvement lessons/few-shots
        query = f"{competition} {modality.value} {metric} {target_column}"
        ideas = [i.to_dict() for i in self._orchestrator.search_ideas(query, competition=competition)]
        memory_ctx = self._self_improve.retrieve_context(query)

        # 6. Build TokenGuard-bounded context messages (pinned invariants protected)
        messages = [
            ContextMessage(
                id="tg-pinned-rules",
                role="system",
                content=(
                    f"Competition={competition} | Modality={modality.value} | Metric={metric} ({direction}). "
                    "Keep all preprocessing strictly inside CV folds. "
                    "Never auto-submit without passing ResearchForge keep-or-revert + human approval gate."
                ),
                priority=Priority.PINNED,
                turn_index=0,
                pinned=True,
            ),
            ContextMessage(
                id="tg-route-decision",
                role="system",
                content=json.dumps(route.to_dict(), sort_keys=True),
                priority=Priority.HIGH,
                turn_index=1,
            ),
            ContextMessage(
                id="tg-factory-spec",
                role="system",
                content=json.dumps(factory_spec, sort_keys=True),
                priority=Priority.HIGH,
                turn_index=2,
            ),
            ContextMessage(
                id="tg-memory-lessons",
                role="system",
                content=json.dumps(memory_ctx, sort_keys=True),
                priority=Priority.NORMAL,
                turn_index=3,
            ),
            ContextMessage(
                id="tg-comind-ideas",
                role="system",
                content=json.dumps({"ideas": ideas}, sort_keys=True),
                priority=Priority.NORMAL,
                turn_index=4,
            ),
        ]
        if data_profile is not None:
            messages.append(
                ContextMessage(
                    id="tg-dataset-profile",
                    role="tool",
                    content=json.dumps(data_profile, sort_keys=True),
                    priority=Priority.TOOL_OUTPUT,
                    turn_index=5,
                )
            )

        guard_res = self._guard.evaluate(
            messages=messages,
            model_id=model_id,
            session_id=session_id,
        )

        payload = {
            "competition": competition,
            "modality": modality.value,
            "metric": metric,
            "direction": direction,
            "localSpecialists": {
                "installed": installed_count,
                "total": len(installed),
                "allInstalled": installed_count == len(installed),
                "dir": self._specialists_dir,
            },
            "route": route.to_dict(),
            "searchConfig": {
                "mcgsExplorationC": round(piecewise_decay_c(0), 4),
                "pesPhase": PESPhase.PLAN.value,
            },
            "factory": factory_spec,
            "dataProfile": data_profile,
            "memoryContext": memory_ctx,
            "ideaPool": ideas,
            "tokenguard": {
                "decision": guard_res.decision.value,
                "reason": guard_res.reason,
                "budget": guard_res.to_dict()["budget"],
                "manifest": guard_res.manifest.to_dict(),
                "tokenizerFallbacks": guard_res.tokenizer_fallbacks,
            },
        }

        if self._audit is not None:
            self._audit.emit(
                event_type=(
                    "master_pipeline_rejected"
                    if guard_res.decision == GuardDecision.REJECT
                    else "master_pipeline_completed"
                ),
                session_id=session_id,
                details={
                    "competition": competition,
                    "modality": modality.value,
                    "primary_specialist": route.primary_specialist,
                    "installed_specialists": installed_count,
                    "tokenguard_decision": guard_res.decision.value,
                },
            )

        return MasterRunResult(
            decision=guard_res.decision,
            competition=competition,
            modality=modality.value,
            installed_count=installed_count,
            total_specialists=len(installed),
            primary_specialist=route.primary_specialist,
            secondary_specialists=route.secondary_specialists,
            safety_gate=route.safety_gate,
            payload=payload,
        )
