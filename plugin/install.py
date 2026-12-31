"""Portable installer for kaggle-agent plugin across CLI coding agents."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List

PLUGIN_DIR = Path(__file__).resolve().parent
SKILL_FILE = PLUGIN_DIR / "SKILL.md"


def _targets(home: Path) -> Dict[str, Path]:
    return {
        "claude-code": home / ".claude" / "skills" / "kaggle-agent" / "SKILL.md",
        "codex": home / ".codex" / "skills" / "kaggle-agent" / "SKILL.md",
        "opencode": home / ".config" / "opencode" / "skills" / "kaggle-agent" / "SKILL.md",
        "gemini-cli": home / ".gemini" / "skills" / "kaggle-agent" / "SKILL.md",
        "antigravity": home / ".gemini" / "config" / "skills" / "kaggle-agent" / "SKILL.md",
    }


def install_for(agent_names: List[str], dry_run: bool = False) -> List[str]:
    home = Path.home()
    target_map = _targets(home)
    installed: List[str] = []
    for name in agent_names:
        dest = target_map[name]
        if dry_run:
            installed.append(f"[DRY-RUN] {name}: {SKILL_FILE} -> {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SKILL_FILE, dest)
        installed.append(f"[INSTALLED] {name}: {dest}")
    return installed


def main() -> int:
    parser = argparse.ArgumentParser(description="Install kaggle-agent SKILL.md for CLI agents.")
    parser.add_argument(
        "--target",
        action="append",
        choices=["claude-code", "codex", "opencode", "gemini-cli", "antigravity", "all"],
        required=True,
        help="Target CLI agent(s).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing files.")
    args = parser.parse_args()

    selected = (
        ["claude-code", "codex", "opencode", "gemini-cli", "antigravity"]
        if "all" in args.target
        else args.target
    )
    for line in install_for(selected, dry_run=args.dry_run):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
