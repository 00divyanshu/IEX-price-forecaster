"""Calendar, cyclical, Indian holiday, and leakage-free lag/rolling features."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def add_calendar_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Add calendar and cyclical time encodings from an IST timestamp column."""
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])

    out["hour"] = ts.dt.hour
    out["day_of_week"] = ts.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["month"] = ts.dt.month
    out["quarter"] = ts.dt.quarter
    out["day_of_year"] = ts.dt.dayofyear

    out["sin_hour"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["sin_doy"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25)
    out["cos_doy"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25)
    out["sin_dow"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["cos_dow"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    return out


def add_holiday_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Flag Indian national/major holidays and adjacent days using `holidays.India()`."""
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    years = sorted({int(y) for y in ts.dt.year.unique()})
    if years:
        years = sorted(set(years + [min(years) - 1, max(years) + 1]))
    in_holidays = holidays.India(years=years)

    dates = ts.dt.date
    out["is_holiday"] = dates.isin(in_holidays).astype("int8")
    out["is_pre_holiday"] = (ts + pd.Timedelta(days=1)).dt.date.isin(in_holidays).astype("int8")
    out["is_post_holiday"] = (ts - pd.Timedelta(days=1)).dt.date.isin(in_holidays).astype("int8")
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    target_col: str = "mcp",
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """Add strictly causal lag and rolling statistics shifted by at least `horizon_hours`.

    Reindexes to a continuous hourly grid before shifting so missing hours never
    silently compress lag intervals, then restores the original timestamps.
    """
    out = df.copy()
    out[ts_col] = pd.to_datetime(out[ts_col])
    out = out.sort_values(ts_col).reset_index(drop=True)

    full_idx = pd.date_range(out[ts_col].min(), out[ts_col].max(), freq="1h")
    grid = out.set_index(ts_col).reindex(full_idx)

    mcp = grid[target_col]
    grid["mcp_lag_24h"] = mcp.shift(24)
    grid["mcp_lag_48h"] = mcp.shift(48)
    grid["mcp_lag_168h"] = mcp.shift(168)

    # Shift by `horizon_hours` before rolling so Day-D predictions never see Day-D actuals
    shifted_mcp = mcp.shift(horizon_hours)
    grid["mcp_roll_mean_24h"] = shifted_mcp.rolling(24, min_periods=12).mean()
    grid["mcp_roll_std_24h"] = shifted_mcp.rolling(24, min_periods=12).std()
    grid["mcp_roll_mean_7d"] = shifted_mcp.rolling(168, min_periods=48).mean()
    grid["mcp_roll_std_7d"] = shifted_mcp.rolling(168, min_periods=48).std()
    grid["mcp_roll_max_7d"] = shifted_mcp.rolling(168, min_periods=48).max()

    if "mcv_mw" in grid.columns:
        mcv = grid["mcv_mw"]
        grid["mcv_lag_24h"] = mcv.shift(24)
        grid["mcv_lag_168h"] = mcv.shift(168)

    restored = grid.loc[out[ts_col]].reset_index().rename(columns={"index": ts_col})
    return restored


def build_all_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply calendar, Indian holiday, and causal lag/rolling feature transforms."""
    out = add_calendar_features(df)
    out = add_holiday_features(out)
    out = add_lag_and_rolling_features(out)
    return out
