"""Idempotent, structure-preserving TokenGuard compaction ladder with explicit manifests."""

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


def _msg_tokens(msg: ContextMessage, count_fn: Callable[[str], int]) -> int:
    return count_fn(msg.content) + 4


def _total_tokens(messages: Sequence[ContextMessage], count_fn: Callable[[str], int]) -> int:
    return sum(_msg_tokens(m, count_fn) for m in messages)


def _content_hash(msg: ContextMessage) -> str:
    payload = f"{msg.role}\x00{msg.content.strip()}".encode("utf-8", "surrogatepass")
    return hashlib.sha256(payload).hexdigest()


def _dedupe(messages: Sequence[ContextMessage]) -> Tuple[List[ContextMessage], List[str]]:
    """Keep pinned and latest protected user/assistant turns in place; drop earlier duplicates."""
    protected = _protected_recent_ids(messages)
    seen: dict[str, int] = {}
    kept: List[ContextMessage | None] = []
    dropped: List[str] = []
    for msg in messages:
        digest = _content_hash(msg)
        if digest in seen:
            idx = seen[digest]
            existing = kept[idx]
            if existing is None or existing.effective_priority() == Priority.PINNED:
                # 2.1b: Keep a protected latest user/assistant turn even if it duplicates a PINNED turn.
                if msg.id in protected and existing is not None:
                    kept.append(msg)
                    continue
                dropped.append(msg.id)
                continue
            if msg.effective_priority() == Priority.PINNED:
                dropped.append(existing.id)
                kept[idx] = None
                seen[digest] = len(kept)
                kept.append(msg)
                continue
            # 2.8 / R9: Evict earlier duplicate in place and append protected turn at its own position.
            if msg.id in protected and (existing.id not in protected or existing.id == msg.id):
                dropped.append(existing.id)
                kept[idx] = None
                seen[digest] = len(kept)
                kept.append(msg)
                continue
            dropped.append(msg.id)
            continue
        seen[digest] = len(kept)
        kept.append(msg)
    return [m for m in kept if m is not None], dropped


def _clip_text(text: str, max_chars: int) -> str:
    head = max_chars // 2
    tail = max_chars - head
    removed = len(text) - max_chars
    return f"{text[:head]}\n{MARKER_SUMMARY} trimmed {removed} chars\n{text[-tail:]}"


def _trim_tool_outputs(
    messages: Sequence[ContextMessage],
    max_chars: int,
) -> Tuple[List[ContextMessage], List[str]]:
    """Progressively clip verbose tool outputs with an explicit marker."""
    out: List[ContextMessage] = []
    summarized: List[str] = []
    for msg in messages:
        if msg.effective_priority() == Priority.TOOL_OUTPUT and len(msg.content) > max_chars:
            clipped = _clip_text(msg.content, max_chars)
            if len(clipped) < len(msg.content):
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
                continue
        out.append(msg)
    return out, summarized


def _clip_oversized_non_pinned(
    messages: Sequence[ContextMessage],
    max_chars: int,
) -> Tuple[List[ContextMessage], List[str]]:
    """Head/tail-clip oversized non-pinned LOW/NORMAL messages; protect HIGH & recent turns (N6)."""
    protected = _protected_recent_ids(messages)
    out: List[ContextMessage] = []
    summarized: List[str] = []
    for msg in messages:
        if (
            msg.effective_priority() in (Priority.LOW, Priority.NORMAL)
            and msg.id not in protected
            and len(msg.content) > max_chars
        ):
            clipped = _clip_text(msg.content, max_chars)
            if len(clipped) < len(msg.content):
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
                continue
        out.append(msg)
    return out, summarized


def _protected_recent_ids(messages: Sequence[ContextMessage]) -> set[str]:
    """Protect the latest user turn and latest assistant turn from summarization."""
    protected: set[str] = set()
    for role in ("user", "assistant"):
        for msg in reversed(messages):
            if msg.role == role:
                protected.add(msg.id)
                break
    return protected


def _summarize_consecutive_low(
    messages: Sequence[ContextMessage],
) -> Tuple[List[ContextMessage], List[str]]:
    """Fold ONLY consecutive runs of LOW/NORMAL non-pinned non-recent messages."""
    protected = _protected_recent_ids(messages)
    out: List[ContextMessage] = []
    summarized: List[str] = []
    run: List[ContextMessage] = []

    def flush_run() -> None:
        if len(run) <= 1:
            out.extend(run)
        else:
            bullets = [
                f"- ({m.role}) {(m.content.strip().splitlines()[0][:100] if m.content.strip() else '<empty>')}"
                for m in run[:8]
            ]
            if len(run) > 8:
                bullets.append(f"- ... ({len(run) - 8} more omitted)")
            out.append(
                ContextMessage(
                    id=f"tg-summary-{run[0].id}",
                    role="system",
                    content=f"{MARKER_SUMMARY} folded {len(run)} messages:\n" + "\n".join(bullets),
                    priority=Priority.NORMAL,
                    turn_index=run[0].turn_index,
                    pinned=False,
                )
            )
            summarized.extend(m.id for m in run)
        run.clear()

    for msg in messages:
        eligible = (
            msg.effective_priority() in (Priority.LOW, Priority.NORMAL)
            and msg.id not in protected
            and MARKER_SUMMARY not in msg.content
        )
        if eligible:
            run.append(msg)
        else:
            flush_run()
            out.append(msg)
    flush_run()
    return out, summarized


def _drop_lowest_non_pinned(
    messages: Sequence[ContextMessage],
    input_budget: int,
    count_fn: Callable[[str], int],
) -> Tuple[List[ContextMessage], List[str]]:
    """Drop non-pinned messages lowest-priority-first in O(n) using running token total."""
    priority_rank = {
        Priority.TOOL_OUTPUT: 0,
        Priority.LOW: 1,
        Priority.NORMAL: 2,
        Priority.HIGH: 3,
        Priority.PINNED: 99,
    }
    protected = _protected_recent_ids(messages)
    # 2.7: Key by (id, position) so a droppable twin sharing a PINNED id can NEVER remove the pinned message!
    indexed = list(enumerate(messages))
    token_map = {pos: _msg_tokens(m, count_fn) for pos, m in indexed}
    running = sum(token_map.values())

    candidates = [
        (pos, m)
        for pos, m in indexed
        if m.effective_priority() != Priority.PINNED
        and m.id not in protected
        and m.effective_priority() != Priority.HIGH
    ]
    candidates.sort(
        key=lambda item: (
            priority_rank[item[1].effective_priority()],
            item[1].turn_index,
            item[1].id,
            item[0],
        )
    )

    drop_positions: set[int] = set()
    dropped_order: List[str] = []
    for pos, cand in candidates:
        if running <= input_budget:
            break
        drop_positions.add(pos)
        dropped_order.append(cand.id)
        running -= token_map[pos]

    current = [m for pos, m in indexed if pos not in drop_positions]
    if dropped_order:
        marker = ContextMessage(
            id="tg-dropped-notice",
            role="system",
            content=f"{MARKER_DROPPED} ids={','.join(dropped_order)}",
            priority=Priority.LOW,
            turn_index=-1,
            pinned=False,
        )
        if running + _msg_tokens(marker, count_fn) <= input_budget:
            current.append(marker)
    return current, dropped_order


def _repair_orphan_tools(messages: Sequence[ContextMessage]) -> List[ContextMessage]:
    """Convert any tool message not immediately following an assistant or tool message to system (2.10)."""
    repaired: List[ContextMessage] = []
    for msg in messages:
        if msg.role == "tool" and (not repaired or repaired[-1].role not in ("assistant", "tool")):
            repaired.append(
                ContextMessage(
                    id=msg.id,
                    role="system",
                    content=msg.content,
                    priority=msg.priority,
                    turn_index=msg.turn_index,
                    pinned=msg.pinned,
                )
            )
        else:
            repaired.append(msg)
    return repaired


def compact_messages(
    messages: Sequence[ContextMessage],
    input_budget: int,
    count_fn: Callable[[str], int],
    max_tool_output_chars: int = 1200,
) -> CompactionResult:
    """Apply dedupe -> progressive trim_tool_output -> clip_oversized -> summarize_runs -> drop+marker."""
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

    for cap in (max_tool_output_chars, max(200, max_tool_output_chars // 2), 200):
        if _total_tokens(current, count_fn) <= input_budget:
            break
        current, s_tool = _trim_tool_outputs(current, cap)
        if s_tool:
            if "trim_tool_output" not in strategies:
                strategies.append("trim_tool_output")
            summarized_ids.extend(s_tool)

    if _total_tokens(current, count_fn) > input_budget:
        current, s_clip = _clip_oversized_non_pinned(current, max(600, max_tool_output_chars))
        if s_clip:
            strategies.append("clip_oversized")
            summarized_ids.extend(s_clip)

    if _total_tokens(current, count_fn) > input_budget:
        current, s_sum = _summarize_consecutive_low(current)
        if s_sum:
            strategies.append("summarize_turns")
            summarized_ids.extend(s_sum)

    if _total_tokens(current, count_fn) > input_budget:
        current, d2 = _drop_lowest_non_pinned(current, input_budget, count_fn)
        if d2:
            strategies.append("truncate_with_marker")
            dropped_ids.extend(d2)

    # N18: If a protected message (last user/assistant or HIGH) still overflows the budget,
    # head-clip it to fit rather than ever dropping the current request silently!
    if _total_tokens(current, count_fn) > input_budget:
        protected = _protected_recent_ids(current)
        clipped_any = False
        rebuilt: List[ContextMessage] = []
        other_tokens = _total_tokens(current, count_fn)
        for msg in current:
            if (msg.id in protected or msg.effective_priority() == Priority.HIGH) and msg.effective_priority() != Priority.PINNED:
                this_tok = _msg_tokens(msg, count_fn)
                avail_tok = max(0, input_budget - (other_tokens - this_tok) - 8)
                if avail_tok >= 16 and this_tok > avail_tok:
                    # M3: Binary-search exact clip length with real count_fn (works for CJK & numeric!).
                    lo, hi = 1, len(msg.content)
                    best = 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        cand = f"{msg.content[:mid]}\n{MARKER_SUMMARY} head-clipped {len(msg.content) - mid} chars"
                        if count_fn(cand) + 4 <= avail_tok:
                            best = mid
                            lo = mid + 1
                        else:
                            hi = mid - 1
                    clipped = f"{msg.content[:best]}\n{MARKER_SUMMARY} head-clipped {len(msg.content) - best} chars"
                    rebuilt.append(
                        ContextMessage(
                            id=msg.id,
                            role=msg.role,
                            content=clipped,
                            priority=msg.priority,
                            turn_index=msg.turn_index,
                            pinned=msg.pinned,
                        )
                    )
                    summarized_ids.append(msg.id)
                    other_tokens = other_tokens - this_tok + _msg_tokens(rebuilt[-1], count_fn)
                    clipped_any = True
                    continue
            rebuilt.append(msg)
        if clipped_any:
            current = rebuilt
            if "clip_protected" not in strategies:
                strategies.append("clip_protected")

    current = _repair_orphan_tools(current)
    tokens_after = _total_tokens(current, count_fn)
    return CompactionResult(
        messages=tuple(current),
        manifest=CompactionManifest(
            kept_ids=tuple(m.id for m in current),
            dropped_ids=tuple(dropped_ids),
            summarized_ids=tuple(dict.fromkeys(summarized_ids)),
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            strategies_used=tuple(strategies),
        ),
        fits_budget=tokens_after <= input_budget,
    )
