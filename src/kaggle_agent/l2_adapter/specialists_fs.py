"""L2 filesystem adapter inspecting locally installed specialist repositories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

_ENTRYPOINT_CANDIDATES: Tuple[str, ...] = (
    "run.py",
    "main.py",
    "run_mlebench.sh",
    "run_ml.sh",
    "kaggle-mle-factory/README.md",
    "python/agents/machine-learning-engineering/README.md",
)


@dataclass(frozen=True)
class InstalledSpecialist:
    """Verified on-disk status for one specialist repository."""

    specialist_id: str
    installed: bool
    path: str
    has_license: bool
    license_file: Optional[str]
    has_readme: bool
    entrypoints: Tuple[str, ...]
    manifests: Tuple[str, ...]
    top_level_files: int

    def to_dict(self) -> dict:
        return {
            "id": self.specialist_id,
            "installed": self.installed,
            "path": self.path,
            "hasLicense": self.has_license,
            "licenseFile": self.license_file,
            "hasReadme": self.has_readme,
            "entrypoints": list(self.entrypoints),
            "manifests": list(self.manifests),
            "topLevelFiles": self.top_level_files,
        }


def inspect_specialist_dir(base_dir: str | Path, specialist_id: str) -> InstalledSpecialist:
    """Safely inspect one specialist folder inside base_dir (prevents path traversal)."""
    root = Path(base_dir).expanduser().resolve()
    target = (root / specialist_id).resolve()
    if root not in target.parents and target != root:
        raise ValueError(f"Invalid specialist path outside root: {specialist_id}")

    if not target.is_dir():
        return InstalledSpecialist(
            specialist_id=specialist_id,
            installed=False,
            path=str(target),
            has_license=False,
            license_file=None,
            has_readme=False,
            entrypoints=(),
            manifests=(),
            top_level_files=0,
        )

    files = [p for p in target.iterdir() if p.is_file()]
    license_match = next(
        (p.name for p in files if p.name.upper().startswith("LICENSE")),
        None,
    )
    has_readme = any(p.name.upper().startswith("README") for p in files)
    entrypoints = tuple(
        rel for rel in _ENTRYPOINT_CANDIDATES if (target / rel).is_file()
    )
    manifests = tuple(
        name
        for name in ("pyproject.toml", "requirements.txt", "setup.py", "uv.lock")
        if (target / name).is_file()
    )
    return InstalledSpecialist(
        specialist_id=specialist_id,
        installed=True,
        path=str(target),
        has_license=license_match is not None,
        license_file=license_match,
        has_readme=has_readme,
        entrypoints=entrypoints,
        manifests=manifests,
        top_level_files=len(files),
    )


def inspect_all_specialists(
    base_dir: str | Path,
    specialist_ids: Tuple[str, ...],
) -> List[InstalledSpecialist]:
    """Inspect every registered specialist ID against local base_dir."""
    return [inspect_specialist_dir(base_dir, sid) for sid in specialist_ids]
