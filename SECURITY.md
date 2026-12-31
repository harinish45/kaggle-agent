# Security Policy

## Reporting a Vulnerability

Please open a private security advisory or contact the repository maintainers directly. Do not file public issues with exploit details.

## Defense-in-Depth Controls

- **Zero network I/O in guard path:** `PreflightGuard` and all L3–L5 logic operate 100% offline.
- **No arbitrary code execution:** `profile_csv` parses CSVs strictly with Python stdlib `csv.DictReader`.
- **Parameterized SQL:** `MemoryStore` uses SQLite bound parameters exclusively.
- **Redacted tamper-evident audit log:** `AuditLogger` strips secret/prompt keys and hash-chains every event with SHA-256.
- **Fail-closed on pinned overflow:** TokenGuard returns `REJECT` (exit code `2`) rather than silently dropping pinned instructions.
- **Bounded memory:** `SessionLedger` enforces `max_sessions` LRU eviction to prevent unbounded growth.
