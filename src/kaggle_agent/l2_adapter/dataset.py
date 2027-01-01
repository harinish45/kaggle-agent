"""Safe offline CSV profiler + deterministic Kaggle submission validator."""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

csv.field_size_limit(min(sys.maxsize, 10_000_000))


@dataclass(frozen=True)
class ColumnProfile:
    """Compact summary statistics for a single CSV column."""

    name: str
    inferred_type: str
    missing_count: int
    unique_count: int
    unique_capped: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    mean_value: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.inferred_type,
            "missing": self.missing_count,
            "unique": self.unique_count,
            "uniqueCapped": self.unique_capped,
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
    truncated: bool
    encoding: str
    columns: tuple[ColumnProfile, ...]
    target_column: Optional[str] = None
    target_distribution: Optional[Dict[str, int]] = None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "rows": self.row_count,
            "columns": self.column_count,
            "truncated": self.truncated,
            "encoding": self.encoding,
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


def _open_csv_with_fallback(path: Path):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            # Probe full file in chunks so a late non-UTF-8 byte falls back cleanly (#8 / N14).
            with path.open("r", encoding=enc, newline="") as probe:
                while probe.read(65536):
                    pass
            return path.open("r", encoding=enc, newline=""), enc
        except UnicodeDecodeError:
            continue
    return path.open("r", encoding="utf-8", errors="replace", newline=""), "utf-8-replace"


def profile_csv(
    csv_path: str | Path,
    target_column: Optional[str] = None,
    max_rows: int = 100000,
    max_uniques: int = 5000,
    max_target_buckets: int = 50,
) -> DatasetProfile:
    """Profile a local CSV using Python stdlib with encoding fallback & explicit truncation flags."""
    resolved = Path(csv_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    handle, enc = _open_csv_with_fallback(resolved)
    with handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"CSV file has no header row: {resolved}")
        if target_column is not None and target_column not in fieldnames:
            raise ValueError(f"Target column '{target_column}' not found in CSV headers: {fieldnames}")

        missing: Dict[str, int] = {col: 0 for col in fieldnames}
        uniques: Dict[str, set[str]] = {col: set() for col in fieldnames}
        capped: Dict[str, bool] = {col: False for col in fieldnames}
        num_count: Dict[str, int] = {col: 0 for col in fieldnames}
        num_sum: Dict[str, float] = {col: 0.0 for col in fieldnames}
        num_min: Dict[str, float] = {}
        num_max: Dict[str, float] = {}
        non_num: Dict[str, int] = {col: 0 for col in fieldnames}
        target_counts: Dict[str, int] = {}
        row_count = 0
        truncated = False

        for row in reader:
            if row_count >= max_rows:
                truncated = True
                break
            row_count += 1
            for col in fieldnames:
                raw = (row.get(col) or "").strip()
                if raw == "":
                    missing[col] += 1
                    continue
                if len(uniques[col]) < max_uniques:
                    uniques[col].add(raw)
                elif raw not in uniques[col]:
                    capped[col] = True
                parsed = _try_float(raw)
                if parsed is not None:
                    num_count[col] += 1
                    num_sum[col] += parsed
                    num_min[col] = parsed if col not in num_min else min(num_min[col], parsed)
                    num_max[col] = parsed if col not in num_max else max(num_max[col], parsed)
                else:
                    non_num[col] += 1
                if target_column and col == target_column:
                    if raw in target_counts or len(target_counts) < max_target_buckets:
                        target_counts[raw] = target_counts.get(raw, 0) + 1
                    else:
                        target_counts["__other__"] = target_counts.get("__other__", 0) + 1

    profiles: List[ColumnProfile] = []
    for col in fieldnames:
        total_non_missing = num_count[col] + non_num[col]
        # Treat >=95% parseable numbers as numeric even with occasional dirty tokens like 'N/A'.
        is_numeric = total_non_missing > 0 and (num_count[col] / total_non_missing) >= 0.95
        mean_val = round(num_sum[col] / num_count[col], 6) if is_numeric else None
        profiles.append(
            ColumnProfile(
                name=col,
                inferred_type="numeric" if is_numeric else "categorical",
                missing_count=missing[col],
                unique_count=len(uniques[col]),
                unique_capped=capped[col],
                min_value=round(num_min[col], 6) if is_numeric else None,
                max_value=round(num_max[col], 6) if is_numeric else None,
                mean_value=mean_val,
            )
        )

    return DatasetProfile(
        path=resolved.name,
        row_count=row_count,
        column_count=len(fieldnames),
        truncated=truncated,
        encoding=enc,
        columns=tuple(profiles),
        target_column=target_column,
        target_distribution=target_counts if target_column else None,
    )


def validate_submission(
    sub_path: str | Path,
    test_path: str | Path,
    id_column: str,
    target_column: str,
    prob_bounds: bool = False,
) -> dict:
    """Deterministic Kaggle submission integrity validator (closes C3)."""
    sub_p = Path(sub_path).expanduser().resolve()
    test_p = Path(test_path).expanduser().resolve()
    if not sub_p.is_file():
        raise FileNotFoundError(f"Submission file not found: {sub_p}")
    if not test_p.is_file():
        raise FileNotFoundError(f"Test file not found: {test_p}")

    test_handle, _ = _open_csv_with_fallback(test_p)
    with test_handle as tf:
        test_reader = csv.DictReader(tf)
        test_fields = list(test_reader.fieldnames or [])
        if id_column not in test_fields:
            raise ValueError(f"ID column '{id_column}' missing from test CSV")
        test_ids = [(row.get(id_column) or "").strip() for row in test_reader]

    errors: List[str] = []
    null_count = 0
    out_of_bounds = 0
    distribution: Dict[str, int] = {}

    sub_handle, _ = _open_csv_with_fallback(sub_p)
    with sub_handle as sf:
        sub_reader = csv.DictReader(sf)
        sub_fields = list(sub_reader.fieldnames or [])
        if id_column not in sub_fields:
            errors.append(f"Missing ID column '{id_column}' in submission.")
        if target_column not in sub_fields:
            errors.append(f"Missing target column '{target_column}' in submission.")
        if errors:
            return {"valid": False, "errors": errors}

        sub_ids: List[str] = []
        for row in sub_reader:
            sub_ids.append((row.get(id_column) or "").strip())
            val = (row.get(target_column) or "").strip()
            if val == "" or val.lower() in {"nan", "null", "none", "inf", "-inf", "infinity", "-infinity", "na", "n/a"}:
                null_count += 1
                continue
            if prob_bounds:
                parsed = _try_float(val)
                if parsed is None or not (0.0 <= parsed <= 1.0):
                    out_of_bounds += 1
            else:
                try:
                    fval = float(val)
                    if not math.isfinite(fval):
                        null_count += 1
                        continue
                except ValueError:
                    pass  # Keep string class labels in non-probability mode.
            if val in distribution or len(distribution) < 50:
                distribution[val] = distribution.get(val, 0) + 1
            else:
                distribution["__other__"] = distribution.get("__other__", 0) + 1

    if len(sub_ids) != len(test_ids):
        errors.append(f"Row count mismatch: submission={len(sub_ids)}, test={len(test_ids)}.")
    if len(set(sub_ids)) != len(sub_ids):
        errors.append("Duplicate IDs found in submission.")
    if sub_ids != test_ids:
        if set(sub_ids) != set(test_ids):
            errors.append("ID set mismatch between submission and test.")
        else:
            errors.append("ID order mismatch between submission and test.")
    if null_count > 0:
        errors.append(f"Found {null_count} null/NaN/Inf predictions.")
    if out_of_bounds > 0:
        errors.append(f"Found {out_of_bounds} predictions outside [0, 1].")

    return {
        "valid": len(errors) == 0,
        "rows": len(sub_ids),
        "testRows": len(test_ids),
        "nullCount": null_count,
        "outOfBoundsCount": out_of_bounds,
        "distribution": distribution,
        "errors": errors,
    }
