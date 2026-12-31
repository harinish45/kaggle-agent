"""AST-enforced L1-L7 layer boundary tests."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "kaggle_agent"

ALLOWED_INTERNAL: dict[str, set[str]] = {
    "l4_model": set(),
    "l5_policy": {"l4_model"},
    "l3_strategy": {"l4_model"},
    "l2_adapter": {"l4_model"},
    "l1_persistence": {"l4_model", "l2_adapter"},
    "l6_guard": {"l4_model", "l5_policy", "l3_strategy", "l2_adapter", "l1_persistence"},
    "l7_surface": {"l4_model", "l5_policy", "l3_strategy", "l2_adapter", "l1_persistence", "l6_guard"},
}

FORBIDDEN_IO_IN_PURE = {"os", "sys", "pathlib", "sqlite3", "socket", "urllib", "http", "subprocess", "random"}


class TestLayerBoundaries(unittest.TestCase):
    def test_inward_imports_only(self) -> None:
        violations: list[str] = []
        for layer, allowed in ALLOWED_INTERNAL.items():
            layer_dir = SRC_ROOT / layer
            self.assertTrue(layer_dir.is_dir(), f"Missing layer directory: {layer_dir}")
            for py_file in layer_dir.glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    modules: list[str] = []
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        modules = [node.module]
                    for mod in modules:
                        if mod.startswith("kaggle_agent."):
                            parts = mod.split(".")
                            if len(parts) >= 2 and parts[1] != layer and parts[1] not in allowed:
                                violations.append(f"{layer}/{py_file.name}: forbidden import {mod}")
                        if layer in {"l4_model", "l5_policy", "l3_strategy"}:
                            root = mod.split(".")[0]
                            if root in FORBIDDEN_IO_IN_PURE:
                                violations.append(f"{layer}/{py_file.name}: forbidden I/O import {mod}")
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
