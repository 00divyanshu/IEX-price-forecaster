"""Side-by-side model benchmarking and winner selection for Phase 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.splits import PREDICTION_COLUMNS, save_predictions
from src.utils.config import PROCESSED_DATA_DIR
from src.utils.metrics import compute_forecast_metrics

DEFAULT_MODEL_FILES: dict[str, str] = {
    "LightGBM": "preds_lgbm.parquet",
    "TimesFM": "preds_timesfm.parquet",
    "Kronos": "preds_kronos.parquet",
    "Naive-24h": "preds_naive_24h.parquet",
}

BENCHMARK_CSV = PROCESSED_DATA_DIR / "benchmark_results.csv"
BENCHMARK_JSON = PROCESSED_DATA_DIR / "benchmark_results.json"
ENSEMBLE_PREDS_PARQUET = PROCESSED_DATA_DIR / "preds_ensemble.parquet"


def load_model_predictions(
    processed_dir: Path = PROCESSED_DATA_DIR,
    model_files: dict[str, str] = DEFAULT_MODEL_FILES,
) -> dict[str, pd.DataFrame]:
    """Load all available model prediction Parquet files with schema validation."""
    loaded: dict[str, pd.DataFrame] = {}
    for model_name, filename in model_files.items():
        path = processed_dir / filename
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{path} missing required columns {missing}")
        df = df[list(PREDICTION_COLUMNS)].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        loaded[model_name] = df
    return loaded


def build_weighted_ensemble(
    model_preds: dict[str, pd.DataFrame],
    model_maes: dict[str, float],
    output_path: Path = ENSEMBLE_PREDS_PARQUET,
) -> pd.DataFrame | None:
    """Create an inverse-MAE weighted ensemble from non-naive models when >= 2 exist."""
    candidates = [name for name in model_preds if name != "Naive-24h"]
    if len(candidates) < 2:
        return None

    base = model_preds[candidates[0]][["timestamp", "y_true"]].copy()
    inv_weights = {name: 1.0 / max(model_maes[name], 1e-6) for name in candidates}
    total_w = sum(inv_weights.values())
    norm_weights = {name: w / total_w for name, w in inv_weights.items()}

    blended = np.zeros(len(base), dtype="float64")
    for name in candidates:
        merged = base[["timestamp"]].merge(
            model_preds[name][["timestamp", "y_pred"]],
            on="timestamp",
            how="inner",
        )
        if len(merged) != len(base):
            return None
        blended += norm_weights[name] * merged["y_pred"].to_numpy(dtype="float64")

    base["y_pred"] = np.clip(blended, 0.0, 10000.0)
    return save_predictions(base, output_path)


def run_benchmark(
    processed_dir: Path = PROCESSED_DATA_DIR,
    csv_path: Path = BENCHMARK_CSV,
    json_path: Path = BENCHMARK_JSON,
    include_ensemble: bool = True,
) -> dict:
    """Evaluate all available models on the shared test window and pick the winner."""
    model_preds = load_model_predictions(processed_dir=processed_dir)
    if not model_preds:
        raise FileNotFoundError(
            f"No prediction files found in {processed_dir}. Run `python -m src.models.baseline_lgbm` first."
        )

    common_ts = set(next(iter(model_preds.values()))["timestamp"])
    for df in model_preds.values():
        common_ts &= set(df["timestamp"])
    if not common_ts:
        raise ValueError("Model prediction files have zero overlapping timestamps.")

    aligned_preds = {
        name: df[df["timestamp"].isin(common_ts)].sort_values("timestamp").reset_index(drop=True)
        for name, df in model_preds.items()
    }

    rows: list[dict] = []
    maes: dict[str, float] = {}
    for name, df in aligned_preds.items():
        metrics = compute_forecast_metrics(df["y_true"].to_numpy(), df["y_pred"].to_numpy())
        maes[name] = metrics["mae"]
        rows.append({"model": name, "n_samples": len(df), **metrics})

    if include_ensemble:
        ensemble_df = build_weighted_ensemble(
            model_preds=aligned_preds,
            model_maes=maes,
            output_path=processed_dir / "preds_ensemble.parquet",
        )
        if ensemble_df is not None:
            ens_metrics = compute_forecast_metrics(
                ensemble_df["y_true"].to_numpy(), ensemble_df["y_pred"].to_numpy()
            )
            rows.append({"model": "Ensemble (Inv-MAE)", "n_samples": len(ensemble_df), **ens_metrics})

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values(["mae", "rmse"], ascending=[True, True])
        .reset_index(drop=True)
    )

    non_naive = leaderboard[leaderboard["model"] != "Naive-24h"]
    winner_row = non_naive.iloc[0] if not non_naive.empty else leaderboard.iloc[0]
    winner_model = str(winner_row["model"])

    leaderboard.to_csv(csv_path, index=False)
    summary = {
        "winner_model": winner_model,
        "test_start": str(min(common_ts)),
        "test_end": str(max(common_ts)),
        "n_samples": int(len(common_ts)),
        "per_metric_winners": {
            "mae": str(leaderboard.loc[leaderboard["mae"].idxmin(), "model"]),
            "rmse": str(leaderboard.loc[leaderboard["rmse"].idxmin(), "model"]),
            "mape_pct": str(leaderboard.loc[leaderboard["mape_pct"].idxmin(), "model"]),
            "smape_pct": str(leaderboard.loc[leaderboard["smape_pct"].idxmin(), "model"]),
        },
        "leaderboard": leaderboard.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark IEX forecasting models.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--no-ensemble", action="store_true")
    args = parser.parse_args()

    summary = run_benchmark(
        processed_dir=args.processed_dir,
        include_ensemble=not args.no_ensemble,
    )
    print(f"Benchmark window: {summary['test_start']} -> {summary['test_end']} ({summary['n_samples']}h)")
    print(f"Winner for Phase 4: {summary['winner_model']}")
    print(pd.DataFrame(summary["leaderboard"]).to_string(index=False))


if __name__ == "__main__":
    main()

