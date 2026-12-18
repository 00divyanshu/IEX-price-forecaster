"""Unit and integration tests for Phase 2 IEX ingestion and feature engineering."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_dataset import merge_feature_sources
from src.features.seasonality import build_all_temporal_features
from src.ingestion.iex_loader import (
    generate_synthetic_iex_data,
    load_iex_files,
    resample_to_hourly,
)
from src.ingestion.news_scraper import aggregate_daily_news, score_text_deterministic
from src.ingestion.weather_api import parse_open_meteo_payloads
from src.utils.config import LoadCenter
from src.utils.metrics import compute_forecast_metrics


def test_iex_csv_loader_handles_preamble_merged_dates_and_hourly_ohlc(tmp_path: Path) -> None:
    csv_path = tmp_path / "iex_snapshot.csv"
    csv_path.write_text(
        "\n".join(
            [
                "Indian Energy Exchange - Day Ahead Market",
                "Generated on 2025-05-01",
                "Date,Time Block,MCP (Rs/MWh),Purchase Bid (MW),Sell Bid (MW),MCV (MW)",
                '01-05-2025,00:00 - 00:15,"4,100.00",8500,9000,7200',
                ',00:15 - 00:30,"4,300.00",8600,9100,7300',
                ',00:30 - 00:45,"4,200.00",8550,9050,7250',
                ',00:45 - 01:00,"4,400.00",8700,9150,7400',
                '01-05-2025,5,"5,000.00",9200,8800,8000',
            ]
        ),
        encoding="utf-8",
    )

    df_15m = load_iex_files([csv_path])
    assert len(df_15m) == 5
    assert df_15m["timestamp"].iloc[0] == pd.Timestamp("2025-05-01 00:00:00")
    assert df_15m["timestamp"].iloc[1] == pd.Timestamp("2025-05-01 00:15:00")
    assert df_15m["timestamp"].iloc[4] == pd.Timestamp("2025-05-01 01:00:00")

    hourly = resample_to_hourly(df_15m)
    assert len(hourly) == 2
    first_hr = hourly.iloc[0]
    assert first_hr["mcp"] == 4250.0
    assert first_hr["mcp_open"] == 4100.0
    assert first_hr["mcp_high"] == 4400.0
    assert first_hr["mcp_low"] == 4100.0
    assert first_hr["mcp_close"] == 4400.0
    assert first_hr["block_count"] == 4


def test_parse_open_meteo_payloads_weighted_averages() -> None:
    centers = (
        LoadCenter("delhi", 28.61, 77.21, 0.6),
        LoadCenter("mumbai", 19.08, 72.88, 0.4),
    )
    payloads = {
        "delhi": {
            "hourly": {
                "time": ["2025-05-01T00:00", "2025-05-01T01:00"],
                "temperature_2m": [35.0, 34.0],
                "relative_humidity_2m": [30.0, 32.0],
                "shortwave_radiation": [0.0, 0.0],
                "wind_speed_10m": [8.0, 7.0],
            }
        },
        "mumbai": {
            "hourly": {
                "time": ["2025-05-01T00:00", "2025-05-01T01:00"],
                "temperature_2m": [30.0, 29.0],
                "relative_humidity_2m": [70.0, 72.0],
                "shortwave_radiation": [0.0, 0.0],
                "wind_speed_10m": [12.0, 11.0],
            }
        },
    }
    df = parse_open_meteo_payloads(payloads, load_centers=centers)
    assert len(df) == 2
    assert np.isclose(df["temp_weighted"].iloc[0], 0.6 * 35.0 + 0.4 * 30.0)
    assert df["temp_max_india"].iloc[0] == 35.0
    assert df["cooling_degree_hours"].iloc[0] == 11.0


def test_news_scoring_and_daily_aggregation() -> None:
    score_bull, risk_bull = score_text_deterministic(
        "Coal shortage and heatwave push India peak power demand higher"
    )
    assert score_bull > 0.5
    assert risk_bull == 1

    score_bear, risk_bear = score_text_deterministic(
        "Early monsoon brings surplus hydro power and price drop"
    )
    assert score_bear < 0.0
    assert risk_bear == 0

    df = aggregate_daily_news(
        articles=[
            {
                "date": date(2025, 5, 1),
                "title": "Heatwave drives peak demand",
                "summary": "",
                "source": "test",
            }
        ],
        start_date="2025-05-01",
        end_date="2025-05-02",
    )
    assert len(df) == 2
    assert df.loc[0, "article_count"] == 1
    assert df.loc[1, "article_count"] == 0
    assert df.loc[1, "sentiment_score"] == 0.0


def test_seasonality_holidays_and_causal_lags() -> None:
    ts = pd.date_range("2025-01-20 00:00:00", "2025-01-28 23:00:00", freq="1h")
    base = pd.DataFrame(
        {
            "timestamp": ts,
            "mcp": np.arange(len(ts), dtype="float64") * 10.0 + 3000.0,
            "mcv_mw": 6000.0,
        }
    )
    feat = build_all_temporal_features(base)

    # Republic Day (26 Jan) should be flagged as an Indian holiday
    rep_day = feat[feat["timestamp"].dt.date == date(2025, 1, 26)]
    pre_rep = feat[feat["timestamp"].dt.date == date(2025, 1, 25)]
    assert (rep_day["is_holiday"] == 1).all()
    assert (pre_rep["is_pre_holiday"] == 1).all()

    # Check causal lag_24h and zero-leakage rolling window
    idx = 200
    assert feat.loc[idx, "mcp_lag_24h"] == feat.loc[idx - 24, "mcp"]

    # Mutating target at idx must not change any lag/rolling feature at idx
    mutated = base.copy()
    mutated.loc[idx, "mcp"] = 99999.0
    feat_mutated = build_all_temporal_features(mutated)
    lag_cols = [
        "mcp_lag_24h",
        "mcp_lag_48h",
        "mcp_lag_168h",
        "mcp_roll_mean_24h",
        "mcp_roll_std_24h",
        "mcp_roll_mean_7d",
    ]
    pd.testing.assert_series_equal(feat.loc[idx, lag_cols], feat_mutated.loc[idx, lag_cols])


def test_end_to_end_merge_and_metrics() -> None:
    df_15m = generate_synthetic_iex_data("2025-04-01", "2025-04-15")
    hourly = resample_to_hourly(df_15m)
    news = aggregate_daily_news([], "2025-04-01", "2025-04-15")
    merged = merge_feature_sources(hourly, weather_hourly=None, news_daily=news)

    assert len(merged) == 15 * 24
    assert {"mcp", "mcp_open", "mcp_high", "mcp_low", "mcp_close", "sin_hour", "mcp_lag_24h"}.issubset(
        merged.columns
    )
    # After 7 days (168h), lag/rolling features should be completely populated
    tail = merged.iloc[168:]
    assert tail["mcp_lag_168h"].isna().sum() == 0

    metrics = compute_forecast_metrics([4000.0, 5000.0], [4200.0, 4800.0])
    assert metrics["mae"] == 200.0
    assert metrics["rmse"] == 200.0
