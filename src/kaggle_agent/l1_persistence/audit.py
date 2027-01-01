"""Append-only, file-locked, HMAC-chained, deeply redacted UTC JSONL audit logger."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from kaggle_agent.l2_adapter.clock import Clock, SystemClock

_GENESIS_HASH = "0" * 64
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_KEY_WORD_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_LONG_SECRET_KEY_TOKENS = (
    "secret",
    "token",
    "key",
    "password",
    "passwd",
    "cookie",
    "authorization",
    "credential",
    "prompt",
)
# R7: Match short tokens on word boundaries so author/pinned/passenger_count/mapping/bypass/shipping stay intact.
_SHORT_SECRET_KEY_WORDS = frozenset({
    "pwd",
    "pass",
    "auth",
    "cvv",
    "pin",
    "ssn",
    "signature",
})
_SECRET_VALUE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"\bsk_live_[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}\b"),
    re.compile(r"\bxox[bpa]-[0-9A-Za-z\-]{8,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b"),
)


_BENIGN_KEYS = frozenset({"strategy_key", "dict_key", "lesson_key", "cache_key", "sort_key"})


def _is_secret_key(key: str) -> bool:
    normalized = _CAMEL_RE.sub("_", key).lower()
    if normalized in _BENIGN_KEYS:
        return False
    if any(tok in normalized for tok in _LONG_SECRET_KEY_TOKENS):
        return True
    words = _KEY_WORD_SPLIT_RE.split(normalized)
    return any(word in _SHORT_SECRET_KEY_WORDS for word in words)


def _scrub_string(value: str) -> str:
    cleaned = value
    for pat in _SECRET_VALUE_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def _redact(obj: Any) -> Any:
    """Type-aware recursive redaction: redact secret strings/containers/bytes, preserve numbers/bools."""
    if isinstance(obj, bytes):
        return _scrub_string(obj.decode("utf-8", errors="replace"))
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_secret_key(str(k)) and v is not None and not isinstance(v, (int, float, bool)):
                out[k] = "[REDACTED]"
            else:
                out[k] = _redact(v)
        return out
    if isinstance(obj, list):
        return [_redact(item) for item in obj]
    if isinstance(obj, str):
        return _scrub_string(obj)
    return obj


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-platform advisory lock (msvcrt on Windows, fcntl on POSIX)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            if lock_path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class AuditLogger:
    """Writes tamper-evident HMAC-SHA256 hash-chained structured events."""

    def __init__(self, path: str | Path, clock: Clock | None = None) -> None:
        self._path = Path(path)
        self._lock_path = self._path.with_suffix(self._path.suffix + ".lock")
        self._key_path = self._path.with_suffix(self._path.suffix + ".key")
        self._anchor_path = self._path.with_suffix(self._path.suffix + ".anchor")
        self._clock = clock or SystemClock()

    def _read_anchor(self) -> Optional[Dict[str, Any]]:
        if not self._anchor_path.is_file():
            return None
        try:
            data = json.loads(self._anchor_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"corrupt": True}
        if (
            not isinstance(data, dict)
            or isinstance(data.get("events"), bool)
            or not isinstance(data.get("events"), int)
            or data["events"] < 0
            or not isinstance(data.get("head_hash"), str)
        ):
            return {"corrupt": True}
        return data

    def _write_anchor(self, events: int, head_hash: str) -> None:
        self._anchor_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"events": events, "head_hash": head_hash}, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(dir=self._anchor_path.parent, prefix=".anchor.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._anchor_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _count_non_empty_lines_unlocked(self) -> int:
        if not self._path.is_file():
            return 0
        with self._path.open("r", encoding="utf-8", errors="replace") as handle:
            return sum(1 for line in handle if line.strip())

    def _load_or_create_key(self) -> bytes:
        if self._key_path.is_file():
            return bytes.fromhex(self._key_path.read_text(encoding="utf-8").strip())
        self._key_path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        self._key_path.write_text(key.hex(), encoding="utf-8")
        try:
            os.chmod(self._key_path, 0o600)
        except OSError:
            pass
        return key

    def _read_last_hash_unlocked(self) -> Tuple[str, bool]:
        if not self._path.is_file():
            return _GENESIS_HASH, False
        size = self._path.stat().st_size
        if size == 0:
            return _GENESIS_HASH, False
        read_len = min(size, 65536)
        with self._path.open("rb") as handle:
            handle.seek(size - read_len)
            tail = handle.read(read_len).decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if not lines:
            return _GENESIS_HASH, False
        try:
            record = json.loads(lines[-1])
            return str(record["event_hash"]), False
        except (json.JSONDecodeError, KeyError):
            return _GENESIS_HASH, True

    @staticmethod
    def _compute_hmac(key: bytes, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(key, canonical, hashlib.sha256).hexdigest()

    def emit(self, event_type: str, session_id: str, details: Dict[str, Any]) -> Dict[str, Any]:
        """Append a deeply redacted, file-locked, HMAC-chained event record."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(self._lock_path):
            key = self._load_or_create_key()
            prev_hash, chain_reset = self._read_last_hash_unlocked()
            redacted = _redact(details)
            if chain_reset:
                redacted = {**redacted, "chain_reset_warning": True}
            record: Dict[str, Any] = {
                "timestamp": self._clock.now_iso(),
                "event_type": event_type,
                "session_id": session_id,
                "details": redacted,
                "prev_hash": prev_hash,
            }
            record["event_hash"] = self._compute_hmac(key, record)
            # R2: Fail closed when an existing anchor is corrupt instead of silently resetting count.
            anchor = self._read_anchor()
            if anchor is not None and anchor.get("corrupt"):
                raise RuntimeError("Audit anchor is corrupt; refusing to append or overwrite.")
            # R1: Seed count from existing log lines when upgrading a pre-v0.5.4 log without an anchor.
            if chain_reset:
                prev_count = 0
            elif anchor is not None:
                prev_count = int(anchor["events"])
            else:
                prev_count = self._count_non_empty_lines_unlocked()
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
            # 5.10: Update external head anchor atomically under the same lock to detect tail truncation/wipe.
            self._write_anchor(prev_count + 1, record["event_hash"])
            return record

    def verify_chain(self) -> Dict[str, Any]:
        """Verify HMAC integrity, linkage, and external head anchor against truncation/wipe."""
        anchor = self._read_anchor()
        if anchor is not None and anchor.get("corrupt"):
            return {"valid": False, "events": 0, "reason": "Audit anchor is corrupt."}
        if not self._path.is_file():
            if anchor is not None and int(anchor["events"]) > 0:
                return {"valid": False, "events": 0, "reason": "Audit log deleted (anchor expects events)."}
            return {"valid": True, "events": 0, "reason": "No audit log yet."}
        if not self._key_path.is_file():
            return {"valid": False, "events": 0, "reason": "Missing audit HMAC key file."}
        key = bytes.fromhex(self._key_path.read_text(encoding="utf-8").strip())
        expected_prev = _GENESIS_HASH
        count = 0
        with self._path.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    return {"valid": False, "events": count, "failedLine": lineno, "reason": "Corrupt JSON line."}
                recorded_hash = record.pop("event_hash", None)
                if record.get("prev_hash") != expected_prev:
                    return {"valid": False, "events": count, "failedLine": lineno, "reason": "Chain linkage broken (fork or deletion)."}
                computed = self._compute_hmac(key, record)
                if not isinstance(recorded_hash, str) or not hmac.compare_digest(recorded_hash, computed):
                    return {"valid": False, "events": count, "failedLine": lineno, "reason": "HMAC mismatch (tampered record)."}
                expected_prev = recorded_hash
                count += 1
        if anchor is not None:
            if count != int(anchor["events"]) or (count > 0 and expected_prev != anchor["head_hash"]):
                return {
                    "valid": False,
                    "events": count,
                    "reason": "Tail truncation or wipe detected (anchor mismatch).",
                }
        return {"valid": True, "events": count, "headHash": expected_prev}
