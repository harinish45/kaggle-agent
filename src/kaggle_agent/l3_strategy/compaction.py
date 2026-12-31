"""Idempotent TokenGuard compaction ladder with explicit non-silent manifests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

from kaggle_agent.l4_model.messages import CompactionManifest, ContextMessage, Priority

MARKER_DROPPED = "[tokenguard-dropped]"
MARKER_SUMMARY = "[tokenguard-summary]"


@dataclass(frozen=True)
class CompactionResult:
    """Output of applying the deterministic compaction ladder."""

    messages: Tuple[ContextMessage, ...]
    manifest: CompactionManifest
    fits_budget: bool


def _total_tokens(messages: Sequence[ContextMessage], count_fn: Callable[[str], int]) -> int:
    return sum(count_fn(m.content) + 4 for m in messages)


def _content_hash(msg: ContextMessage) -> str:
    payload = f"{msg.role}\x00{msg.content.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _dedupe(
    messages: Sequence[ContextMessage],
) -> Tuple[List[ContextMessage], List[str]]:
    """Keep first pinned occurrence or latest duplicate non-pinned message."""
    seen: dict[str, int] = {}
    kept: List[ContextMessage] = []
    dropped: List[str] = []
    for msg in messages:
        digest = _content_hash(msg)
        if digest in seen:
            idx = seen[digest]
            existing = kept[idx]
            if existing.effective_priority() == Priority.PINNED:
                dropped.append(msg.id)
                continue
            if msg.effective_priority() == Priority.PINNED:
                dropped.append(existing.id)
                kept[idx] = msg
                continue
            dropped.append(msg.id)
            continue
        seen[digest] = len(kept)
        kept.append(msg)
    return kept, dropped


def _trim_tool_outputs(
    messages: Sequence[ContextMessage],
    max_chars: int,
) -> Tuple[List[ContextMessage], List[str]]:
    """Deterministically clip verbose tool outputs with an explicit marker."""
    out: List[ContextMessage] = []
    summarized: List[str] = []
    for msg in messages:
        if (
            msg.effective_priority() == Priority.TOOL_OUTPUT
            and MARKER_SUMMARY not in msg.content
            and len(msg.content) > max_chars
        ):
            head = max_chars // 2
            tail = max_chars - head
            clipped = f"{msg.content[:head]}\n{MARKER_SUMMARY} trimmed {len(msg.content) - max_chars} chars\n{msg.content[-tail:]}"
            out.append(
                ContextMessage(
                    id=msg.id,
                    role=msg.role,
                    content=clipped,
                    priority=msg.priority,
                    turn_index=msg.turn_index,
                    pinned=msg.pinned,
                )
            )
            summarized.append(msg.id)
        else:
            out.append(msg)
    return out, summarized


def _summarize_low_priority(
    messages: Sequence[ContextMessage],
) -> Tuple[List[ContextMessage], List[str]]:
    """Fold consecutive LOW/NORMAL non-pinned messages into a single explicit summary marker."""
    low_msgs = [m for m in messages if m.effective_priority() in (Priority.LOW, Priority.NORMAL) and MARKER_SUMMARY not in m.content]
    if len(low_msgs) <= 1:
        return list(messages), []

    drop_set = {m.id for m in low_msgs}
    bullets = [f"- ({m.role}) {m.content.strip().splitlines()[0][:100]}" for m in low_msgs[:8]]
    if len(low_msgs) > 8:
        bullets.append(f"- ... ({len(low_msgs) - 8} more omitted)")
    summary_msg = ContextMessage(
        id="tg-summary-turns",
        role="system",
        content=f"{MARKER_SUMMARY} folded {len(low_msgs)} messages:\n" + "\n".join(bullets),
        priority=Priority.NORMAL,
        turn_index=low_msgs[0].turn_index,
        pinned=False,
    )
    out: List[ContextMessage] = []
    inserted = False
    for msg in messages:
        if msg.id in drop_set:
            if not inserted:
                out.append(summary_msg)
                inserted = True
            continue
        out.append(msg)
    return out, [m.id for m in low_msgs]


def _drop_lowest_non_pinned(
    messages: Sequence[ContextMessage],
    input_budget: int,
    count_fn: Callable[[str], int],
) -> Tuple[List[ContextMessage], List[str]]:
    """Drop non-pinned messages lowest-priority-first until fitting budget."""
    priority_rank = {
        Priority.TOOL_OUTPUT: 0,
        Priority.LOW: 1,
        Priority.NORMAL: 2,
        Priority.HIGH: 3,
        Priority.PINNED: 99,
    }
    candidates = [
        m for m in messages if m.effective_priority() != Priority.PINNED
    ]
    candidates.sort(key=lambda m: (priority_rank[m.effective_priority()], m.turn_index, m.id))

    current = list(messages)
    dropped: List[str] = []
    for cand in candidates:
        if _total_tokens(current, count_fn) <= input_budget:
            break
        current = [m for m in current if m.id != cand.id]
        dropped.append(cand.id)
    if dropped:
        marker = ContextMessage(
            id="tg-dropped-notice",
            role="system",
            content=f"{MARKER_DROPPED} ids={','.join(dropped)}",
            priority=Priority.LOW,
            turn_index=-1,
            pinned=False,
        )
        if _total_tokens(current + [marker], count_fn) <= input_budget:
            current.append(marker)
    return current, dropped


def compact_messages(
    messages: Sequence[ContextMessage],
    input_budget: int,
    count_fn: Callable[[str], int],
    max_tool_output_chars: int = 1200,
) -> CompactionResult:
    """Apply dedupe -> trim_tool_output -> summarize_turns -> drop_lowest+marker (idempotent)."""
    tokens_before = _total_tokens(messages, count_fn)
    if tokens_before <= input_budget:
        return CompactionResult(
            messages=tuple(messages),
            manifest=CompactionManifest(
                kept_ids=tuple(m.id for m in messages),
                tokens_before=tokens_before,
                tokens_after=tokens_before,
            ),
            fits_budget=True,
        )

    strategies: List[str] = []
    dropped_ids: List[str] = []
    summarized_ids: List[str] = []

    current, d1 = _dedupe(messages)
    if d1:
        strategies.append("dedupe")
        dropped_ids.extend(d1)

    if _total_tokens(current, count_fn) > input_budget:
        current, s1 = _trim_tool_outputs(current, max_tool_output_chars)
        if s1:
            strategies.append("drop_tool_output")
            summarized_ids.extend(s1)

    if _total_tokens(current, count_fn) > input_budget:
        current, s2 = _summarize_low_priority(current)
        if s2:
            strategies.append("summarize_turns")
            summarized_ids.extend(s2)

    if _total_tokens(current, count_fn) > input_budget:
        current, d2 = _drop_lowest_non_pinned(current, input_budget, count_fn)
        if d2:
            strategies.append("truncate_with_marker")
            dropped_ids.extend(d2)

    tokens_after = _total_tokens(current, count_fn)
    fits = tokens_after <= input_budget
    return CompactionResult(
        messages=tuple(current),
        manifest=CompactionManifest(
            kept_ids=tuple(m.id for m in current),
            dropped_ids=tuple(dropped_ids),
            summarized_ids=tuple(summarized_ids),
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            strategies_used=tuple(strategies),
        ),
        fits_budget=fits,
    )
