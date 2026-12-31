"""Safe offline CSV profiler (fixes upstream hardcoded ./input/train.csv bug)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ColumnProfile:
    """Compact summary statistics for a single CSV column."""

    name: str
    inferred_type: str
    missing_count: int
    unique_count: int
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    mean_value: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.inferred_type,
            "missing": self.missing_count,
            "unique": self.unique_count,
            "min": self.min_value,
            "max": self.max_value,
            "mean": self.mean_value,
        }


@dataclass(frozen=True)
class DatasetProfile:
    """Compact token-efficient profile of a tabular CSV dataset."""

    path: str
    row_count: int
    column_count: int
    columns: tuple[ColumnProfile, ...]
    target_column: Optional[str] = None
    target_distribution: Optional[Dict[str, int]] = None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "rows": self.row_count,
            "columns": self.column_count,
            "targetColumn": self.target_column,
            "targetDistribution": self.target_distribution,
            "schema": [c.to_dict() for c in self.columns],
        }


def _try_float(value: str) -> Optional[float]:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except ValueError:
        return None


def profile_csv(
    csv_path: str | Path,
    target_column: Optional[str] = None,
    max_rows: int = 100000,
) -> DatasetProfile:
    """Profile a local CSV using Python stdlib without executing any code."""
    resolved = Path(csv_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"CSV file has no header row: {resolved}")

        missing: Dict[str, int] = {col: 0 for col in fieldnames}
        uniques: Dict[str, set[str]] = {col: set() for col in fieldnames}
        num_count: Dict[str, int] = {col: 0 for col in fieldnames}
        num_sum: Dict[str, float] = {col: 0.0 for col in fieldnames}
        num_min: Dict[str, float] = {}
        num_max: Dict[str, float] = {}
        non_num: Dict[str, int] = {col: 0 for col in fieldnames}
        target_counts: Dict[str, int] = {}
        row_count = 0

        for row in reader:
            row_count += 1
            for col in fieldnames:
                raw = (row.get(col) or "").strip()
                if raw == "":
                    missing[col] += 1
                    continue
                if len(uniques[col]) < 5000:
                    uniques[col].add(raw)
                parsed = _try_float(raw)
                if parsed is not None:
                    num_count[col] += 1
                    num_sum[col] += parsed
                    num_min[col] = parsed if col not in num_min else min(num_min[col], parsed)
                    num_max[col] = parsed if col not in num_max else max(num_max[col], parsed)
                else:
                    non_num[col] += 1
                if target_column and col == target_column and len(target_counts) < 50:
                    target_counts[raw] = target_counts.get(raw, 0) + 1
            if row_count >= max_rows:
                break

    profiles: List[ColumnProfile] = []
    for col in fieldnames:
        is_numeric = num_count[col] > 0 and non_num[col] == 0
        mean_val = round(num_sum[col] / num_count[col], 6) if is_numeric else None
        profiles.append(
            ColumnProfile(
                name=col,
                inferred_type="numeric" if is_numeric else "categorical",
                missing_count=missing[col],
                unique_count=len(uniques[col]),
                min_value=round(num_min[col], 6) if is_numeric else None,
                max_value=round(num_max[col], 6) if is_numeric else None,
                mean_value=mean_val,
            )
        )

    return DatasetProfile(
        path=resolved.name,
        row_count=row_count,
        column_count=len(fieldnames),
        columns=tuple(profiles),
        target_column=target_column if target_column in fieldnames else None,
        target_distribution=target_counts if target_column in fieldnames else None,
    )
