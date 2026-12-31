# Contributing

## Architecture Rules (L1–L7)

Dependencies flow strictly inward:
- `l4_model`: zero imports from any other `kaggle_agent` layer; zero I/O.
- `l5_policy`: may import `l4_model` only; zero I/O.
- `l3_strategy`: may import `l4_model` only; zero I/O.
- `l2_adapter`: narrow interfaces and fail-safe adapters.
- `l1_persistence`: append-only audit logs, SQLite WAL store, bounded `SessionLedger`.
- `l6_guard`: orchestrates `l1–l5`; zero network I/O.
- `l7_surface`: thin CLI entry point only.

Enforced automatically by `tests/test_layer_boundaries.py`.

## Commit Format

Use Conventional Commits:
`<type>(<scope>): <imperative lowercase subject <=72 chars, no trailing period>`

Include footers where relevant: `Refs:`, `Security-Layer:`, `Tested:`.

## Verification

```bash
python -m compileall -q src tests plugin
PYTHONPATH=src python -m unittest discover -s tests -v
```
