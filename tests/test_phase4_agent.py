"""Unit and integration tests for Phase 4 AI Trader Agent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agent.trader_agent import (
    assign_trading_signals,
    compute_historical_thresholds,
    generate_trader_brief,
    run_trader_agent,
)
from src.models.splits import save_predictions


def test_historical_thresholds_exclude_test_window() -> None:
    ts = pd.date_range("2025-05-01", periods=240, freq="1h")
    prices = np.full(240, 4000.0)
    prices[:168] = np.linspace(3000.0, 5000.0, 168)
    # Extreme values in test window must NOT leak into thresholds
    prices[168:] = 9999.0
    features = pd.DataFrame({"timestamp": ts, "mcp": prices})

    thr = compute_historical_thresholds(features, test_start_ts=ts[168])
    assert thr["p25"] < 4000.0
    assert thr["p75"] <= 5000.0


def test_assign_trading_signals_rules_and_spike_threshold() -> None:
    ts = pd.date_range("2025-05-10", periods=4, freq="1h")
    forecast = pd.DataFrame(
        {
            "timestamp": ts,
            "y_true": [3000.0, 4200.0, 5500.0, 6500.0],
            "y_pred": [3100.0, 4200.0, 5300.0, 6500.0],
            "mcp_lag_24h": [3500.0, 4220.0, 4800.0, 5000.0],
            "temp_weighted": [26.0, 29.0, 34.0, 37.0],
            "supply_risk_flag": [0, 0, 0, 1],
        }
    )
    thresholds = {"p25": 3300.0, "p75": 5200.0, "mean_7d": 4200.0, "spike_threshold": 6000.0}
    out = assign_trading_signals(forecast, thresholds=thresholds)

    assert list(out["signal"]) == ["BUY", "WAIT", "SELL", "SELL"]
    assert list(out["direction"]) == ["DOWN", "FLAT", "UP", "UP"]
    assert out["confidence"].iloc[3] == "HIGH"
    assert out["rationale"].isna().sum() == 0


def test_end_to_end_trader_agent_offline_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    ts = pd.date_range("2025-05-01", periods=240, freq="1h")
    features = pd.DataFrame(
        {
            "timestamp": ts,
            "mcp": np.linspace(3200.0, 5800.0, 240),
            "temp_weighted": 30.0,
            "temp_max_india": 38.0,
            "cooling_degree_hours": 14.0,
            "sentiment_score": 0.3,
            "supply_risk_flag": 0,
            "headline_summary": "Steady grid operation.",
            "mcp_lag_24h": np.linspace(3100.0, 5500.0, 240),
            "mcp_roll_mean_7d": 4300.0,
        }
    )
    features.to_parquet(tmp_path / "features_hourly.parquet", index=False)

    test_slice = features.tail(48)
    save_predictions(
        pd.DataFrame(
            {
                "timestamp": test_slice["timestamp"],
                "y_true": test_slice["mcp"],
                "y_pred": test_slice["mcp"] + 50.0,
            }
        ),
        tmp_path / "preds_lgbm.parquet",
    )
    (tmp_path / "benchmark_results.json").write_text(
        json.dumps({"winner_model": "LightGBM"}), encoding="utf-8"
    )

    signals_df, brief = run_trader_agent(
        processed_dir=tmp_path,
        features_path=tmp_path / "features_hourly.parquet",
        benchmark_json=tmp_path / "benchmark_results.json",
        signals_output=tmp_path / "trader_signals.parquet",
        brief_output=tmp_path / "trader_brief.json",
        use_llm=True,  # still falls back cleanly without API keys
    )

    assert len(signals_df) == 48
    assert brief["generation_mode"] == "deterministic"
    assert brief["winner_model"] == "LightGBM"
    assert (tmp_path / "trader_signals.parquet").exists()
    assert (tmp_path / "trader_brief.json").exists()

    # Verify standalone brief generator
    b2 = generate_trader_brief(signals_df, "LightGBM", brief["thresholds"], use_llm=False)
    assert len(b2["key_drivers"]) == 3
