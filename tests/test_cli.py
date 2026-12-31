"""End-to-end CLI tests verifying JSON output and exit codes (0, 2, 1)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from kaggle_agent.l7_surface.cli import main


def _run_cli(args: list[str], env: dict[str, str]) -> tuple[int, dict]:
    buf = io.StringIO()
    with patch.dict(os.environ, env, clear=False), redirect_stdout(buf):
        code = main(args)
    return code, json.loads(buf.getvalue())


class TestCLI(unittest.TestCase):
    def test_cli_workflow_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "KAGGLE_AGENT_DB_PATH": str(Path(tmp) / "mem.sqlite3"),
                "KAGGLE_AGENT_AUDIT_PATH": str(Path(tmp) / "audit.jsonl"),
                "KAGGLE_AGENT_SESSION_LIMIT": "50000",
            }
            code, out = _run_cli(["init"], env)
            self.assertEqual(code, 0)
            self.assertEqual(out["status"], "initialized")

            code, out = _run_cli(
                [
                    "record",
                    "--competition", "demo",
                    "--task-type", "cv_baseline",
                    "--strategy", "stratified_lgbm",
                    "--code-summary", "5-fold StratifiedKFold LightGBM baseline",
                    "--metric-name", "accuracy",
                    "--direction", "maximize",
                    "--metric-before", "0.50",
                    "--metric-after", "0.79",
                    "--outcome", "improved",
                    "--tokens-used", "1200",
                ],
                env,
            )
            self.assertEqual(code, 0)
            self.assertEqual(out["outcome"], "IMPROVED")

            code, out = _run_cli(["status"], env)
            self.assertEqual(code, 0)
            self.assertEqual(out["episodeCount"], 1)

            # Test TokenGuard REJECT exit code 2
            ctx_path = Path(tmp) / "big.json"
            ctx_path.write_text(
                json.dumps({"messages": [{"id": "p", "role": "system", "content": "X" * 300000, "pinned": True}]}),
                encoding="utf-8",
            )
            code, out = _run_cli(["check", "--input", str(ctx_path), "--model", "local-default"], env)
            self.assertEqual(code, 2)
            self.assertEqual(out["decision"], "REJECT")


if __name__ == "__main__":
    unittest.main()
