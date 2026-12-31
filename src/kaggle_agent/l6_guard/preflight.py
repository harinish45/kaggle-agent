"""Offline pre-flight TokenGuard (ALLOW | SHRINK | REJECT) with zero network I/O."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from kaggle_agent.l1_persistence.audit import AuditLogger
from kaggle_agent.l1_persistence.ledger import SessionLedger
from kaggle_agent.l2_adapter.tokenizer import ResilientTokenizer
from kaggle_agent.l3_strategy.compaction import compact_messages
from kaggle_agent.l4_model.config import AgentConfig
from kaggle_agent.l4_model.messages import CompactionManifest, ContextMessage, GuardDecision
from kaggle_agent.l5_policy.budget import BudgetPlan, compute_budget_plan


@dataclass(frozen=True)
class PreflightResult:
    """Typed outcome of a TokenGuard pre-flight check."""

    decision: GuardDecision
    budget: BudgetPlan
    messages: Tuple[ContextMessage, ...]
    manifest: CompactionManifest
    reason: str
    tokenizer_fallbacks: int = 0

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.value,
            "reason": self.reason,
            "budget": {
                "modelId": self.budget.model_id,
                "contextWindow": self.budget.context_window,
                "outputReserve": self.budget.output_reserve,
                "safetyMargin": self.budget.safety_margin,
                "inputBudget": self.budget.input_budget,
                "sessionRemaining": self.budget.session_remaining,
                "effectiveInputBudget": self.budget.effective_input_budget,
            },
            "manifest": self.manifest.to_dict(),
            "tokenizerFallbacks": self.tokenizer_fallbacks,
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "priority": m.effective_priority().value,
                    "pinned": m.pinned,
                    "content": m.content,
                }
                for m in self.messages
            ],
        }


class PreflightGuard:
    """Enforces deterministic token budgets offline before any LLM dispatch."""

    def __init__(
        self,
        config: AgentConfig,
        tokenizer: ResilientTokenizer | None = None,
        ledger: SessionLedger | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self._config = config
        self._tokenizer = tokenizer or ResilientTokenizer()
        self._ledger = ledger or SessionLedger(config.max_session_tokens)
        self._audit = audit

    def evaluate(
        self,
        messages: Sequence[ContextMessage],
        model_id: Optional[str] = None,
        session_id: str = "default",
        tenant_id: str = "default",
        commit_session: bool = False,
    ) -> PreflightResult:
        """Evaluate messages against model + session budget and compact if needed."""
        model = self._config.resolve_model(model_id)
        snap = self._ledger.snapshot(tenant_id, session_id)
        budget = compute_budget_plan(model, self._config.tokenguard, snap.remaining_tokens)

        result = compact_messages(
            messages=messages,
            input_budget=budget.effective_input_budget,
            count_fn=self._tokenizer.count,
            max_tool_output_chars=self._config.tokenguard.max_tool_output_chars,
        )

        if not result.fits_budget:
            decision = GuardDecision.REJECT
            reason = (
                f"Input ({result.manifest.tokens_after} tok) exceeds effective budget "
                f"({budget.effective_input_budget} tok) even after compaction; "
                "pinned content cannot be dropped silently."
            )
        elif result.manifest.tokens_after < result.manifest.tokens_before or result.manifest.strategies_used:
            decision = GuardDecision.SHRINK
            reason = f"Compacted via {', '.join(result.manifest.strategies_used)} to fit budget."
        else:
            decision = GuardDecision.ALLOW
            reason = "Messages fit within input and session budgets."

        if commit_session and decision != GuardDecision.REJECT:
            self._ledger.record(tenant_id, session_id, result.manifest.tokens_after)

        if self._audit is not None:
            event_type = (
                "guard_rejected"
                if decision == GuardDecision.REJECT
                else "compaction_applied"
                if decision == GuardDecision.SHRINK
                else "guard_allowed"
            )
            self._audit.emit(
                event_type=event_type,
                session_id=session_id,
                details={
                    "model_id": budget.model_id,
                    "decision": decision.value,
                    "tokens_before": result.manifest.tokens_before,
                    "tokens_after": result.manifest.tokens_after,
                    "strategies_used": list(result.manifest.strategies_used),
                    "tokenizer_fallbacks": self._tokenizer.fallback_count,
                },
            )

        return PreflightResult(
            decision=decision,
            budget=budget,
            messages=result.messages,
            manifest=result.manifest,
            reason=reason,
            tokenizer_fallbacks=self._tokenizer.fallback_count,
        )
