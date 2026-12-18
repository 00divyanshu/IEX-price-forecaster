"""Shared chronological train/validation/test split and prediction schema utilities.

Guarantees that LightGBM, TimesFM, Kronos, and any baseline/ensemble are evaluated
on the exact same holdout test window without temporal leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils.config import PROCESSED_DATA_DIR

PREDICTION_COLUMNS: tuple[str, ...] = ("timestamp", "y_true", "y_pred")
SPLIT_MANIFEST_JSON = PROCESSED_DATA_DIR / "split_manifest.json"


@dataclass(frozen=True)
class ChronologicalSplits:
    """Container for strictly ordered train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_hours: int
    test_hours: int

    def to_manifest(self) -> dict:
        return {
            "total_rows": len(self.train) + len(self.val) + len(self.test),
            "train_rows": len(self.train),
            "val_rows": len(self.val),
            "test_rows": len(self.test),
            "val_hours": self.val_hours,
            "test_hours": self.test_hours,
            "train_start": str(self.train["timestamp"].min()),
            "train_end": str(self.train["timestamp"].max()),
            "val_start": str(self.val["timestamp"].min()),
            "val_end": str(self.val["timestamp"].max()),
            "test_start": str(self.test["timestamp"].min()),
            "test_end": str(self.test["timestamp"].max()),
        }


def compute_split_sizes(
    total_rows: int,
    val_hours: int | None = None,
    test_hours: int | None = None,
) -> tuple[int, int]:
    """Choose day-aligned validation and test window sizes (~10% each, 240h on 90d)."""
    if total_rows < 72:
        raise ValueError(f"Need at least 72 hourly rows to split cleanly, got {total_rows}.")

    if val_hours is not None and test_hours is not None:
        if val_hours + test_hours >= total_rows:
            raise ValueError("val_hours + test_hours must be smaller than total_rows.")
        return int(val_hours), int(test_hours)

    if total_rows == 2160:
        default_val, default_test = 240, 240
    else:
        block = max(24, (round(total_rows * 0.10 / 24.0)) * 24)
        max_holdout = max(24, ((int(total_rows * 0.30)) // 24) * 24)
        block = min(block, max_holdout)
        default_val, default_test = block, block

    eff_val = int(val_hours) if val_hours is not None else default_val
    eff_test = int(test_hours) if test_hours is not None else default_test
    if eff_val + eff_test >= total_rows:
        raise ValueError("val_hours + test_hours must leave at least 1 row for training.")
    return eff_val, eff_test


def get_chronological_splits(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    val_hours: int | None = None,
    test_hours: int | None = None,
    manifest_path: Path | None = SPLIT_MANIFEST_JSON,
) -> ChronologicalSplits:
    """Split an hourly dataset chronologically into train / val / test slices."""
    ordered = df.copy()
    ordered[ts_col] = pd.to_datetime(ordered[ts_col])
    ordered = ordered.sort_values(ts_col).reset_index(drop=True)

    eff_val, eff_test = compute_split_sizes(len(ordered), val_hours=val_hours, test_hours=test_hours)
    train_end = len(ordered) - eff_val - eff_test
    val_end = len(ordered) - eff_test

    splits = ChronologicalSplits(
        train=ordered.iloc[:train_end].copy().reset_index(drop=True),
        val=ordered.iloc[train_end:val_end].copy().reset_index(drop=True),
        test=ordered.iloc[val_end:].copy().reset_index(drop=True),
        val_hours=eff_val,
        test_hours=eff_test,
    )

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(splits.to_manifest(), indent=2), encoding="utf-8")

    return splits


def save_predictions(
    df_preds: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """Validate and save standardized prediction Parquet (`timestamp`, `y_true`, `y_pred`)."""
    missing = [col for col in PREDICTION_COLUMNS if col not in df_preds.columns]
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {missing}")

    clean = df_preds[list(PREDICTION_COLUMNS)].copy()
    clean["timestamp"] = pd.to_datetime(clean["timestamp"])
    clean["y_true"] = pd.to_numeric(clean["y_true"], errors="raise")
    clean["y_pred"] = pd.to_numeric(clean["y_pred"], errors="raise")
    clean = clean.sort_values("timestamp").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(output_path, index=False)
    return clean

