"""Unit and integration tests for Phase 3 splits, LightGBM baseline, and benchmarking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_dataset import merge_feature_sources
from src.ingestion.iex_loader import generate_synthetic_iex_data, resample_to_hourly
from src.ingestion.news_scraper import aggregate_daily_news
from src.models.baseline_lgbm import (
    LEAKAGE_AND_NON_FEATURE_COLS,
    select_feature_columns,
    train_and_evaluate_lgbm,
)
from src.models.benchmark import run_benchmark
from src.models.splits import get_chronological_splits, save_predictions


def test_chronological_splits_exact_90d_boundaries(tmp_path: Path) -> None:
    ts = pd.date_range("2025-01-01", periods=2160, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "mcp": np.linspace(3000, 5000, 2160)})

    splits = get_chronological_splits(df, manifest_path=tmp_path / "split_manifest.json")
    assert len(splits.train) == 1680
    assert len(splits.val) == 240
    assert len(splits.test) == 240
    assert splits.train["timestamp"].max() < splits.val["timestamp"].min()
    assert splits.val["timestamp"].max() < splits.test["timestamp"].min()
    assert (tmp_path / "split_manifest.json").exists()


def test_select_feature_columns_excludes_leakage() -> None:
    df_15m = generate_synthetic_iex_data("2025-04-01", "2025-04-30")
    hourly = resample_to_hourly(df_15m)
    news = aggregate_daily_news([], "2025-04-01", "2025-04-30")
    features = merge_feature_sources(hourly, weather_hourly=None, news_daily=news)

    cols = select_feature_columns(features)
    assert not (set(cols) & LEAKAGE_AND_NON_FEATURE_COLS)
    assert "mcp_lag_24h" in cols
    assert "sin_hour" in cols


def test_lgbm_pipeline_and_benchmark(tmp_path: Path) -> None:
    df_15m = generate_synthetic_iex_data("2025-04-01", "2025-05-15")
    hourly = resample_to_hourly(df_15m)
    news = aggregate_daily_news([], "2025-04-01", "2025-05-15")
    features = merge_feature_sources(hourly, weather_hourly=None, news_daily=news)

    feat_path = tmp_path / "features_hourly.parquet"
    features.to_parquet(feat_path, index=False)

    preds_lgbm = tmp_path / "preds_lgbm.parquet"
    preds_naive = tmp_path / "preds_naive_24h.parquet"
    imp_csv = tmp_path / "lgbm_feature_importance.csv"
    model_txt = tmp_path / "lgbm_model.txt"

    result = train_and_evaluate_lgbm(
        features_path=feat_path,
        preds_path=preds_lgbm,
        naive_preds_path=preds_naive,
        importance_path=imp_csv,
        model_path=model_txt,
        val_hours=96,
        test_hours=96,
    )
    assert result["test_rows"] == 96
    assert preds_lgbm.exists()
    assert preds_naive.exists()
    assert imp_csv.exists()
    assert model_txt.exists()

    lgbm_df = pd.read_parquet(preds_lgbm)
    assert list(lgbm_df.columns) == ["timestamp", "y_true", "y_pred"]
    assert lgbm_df["y_pred"].isna().sum() == 0

    save_predictions(
        pd.DataFrame(
            {
                "timestamp": lgbm_df["timestamp"],
                "y_true": lgbm_df["y_true"],
                "y_pred": lgbm_df["y_true"] + 50.0,
            }
        ),
        tmp_path / "preds_timesfm.parquet",
    )
    save_predictions(
        pd.DataFrame(
            {
                "timestamp": lgbm_df["timestamp"],
                "y_true": lgbm_df["y_true"],
                "y_pred": lgbm_df["y_true"] + 150.0,
            }
        ),
        tmp_path / "preds_kronos.parquet",
    )

    summary = run_benchmark(
        processed_dir=tmp_path,
        csv_path=tmp_path / "benchmark_results.csv",
        json_path=tmp_path / "benchmark_results.json",
    )
    assert summary["n_samples"] == 96
    assert summary["winner_model"] in {"TimesFM", "Ensemble (Inv-MAE)"}
    assert (tmp_path / "benchmark_results.csv").exists()
    assert (tmp_path / "preds_ensemble.parquet").exists()

