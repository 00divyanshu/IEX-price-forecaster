"""IEX Day-Ahead Market (DAM) price and volume loader + realistic sample generator.

Supports:
1. Loading manually exported IEX Market Snapshot CSV / Excel files from `data/raw/`.
2. Resampling 15-minute blocks (96/day) into hourly blocks (24/day) with OHLC stats
   compatible with both tabular ML (LightGBM) and candlestick models (Kronos).
3. Generating realistic synthetic IEX DAM data when raw files are not yet present.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.utils.config import (
    IEX_15MIN_PARQUET,
    IEX_HOURLY_PARQUET,
    RAW_DATA_DIR,
    ensure_data_dirs,
)

# Canonical column aliases matched case-insensitively after collapsing whitespace/symbols
_COLUMN_PATTERNS: dict[str, tuple[str, ...]] = {
    "date": (r"^date$", r"^delivery.?date$", r"^trade.?date$"),
    "time_block": (r"^time.?block$", r"^block$", r"^time.?slot$", r"^period$"),
    "hour": (r"^hour$", r"^hr$"),
    "mcp": (
        r"^mcp",
        r"market.?clearing.?price",
        r"^price",
    ),
    "mcv_mw": (
        r"^mcv",
        r"cleared.?volume",
        r"final.?scheduled.?volume",
        r"scheduled.?volume",
    ),
    "purchase_bid_mw": (r"purchase.?bid", r"buy.?bid"),
    "sell_bid_mw": (r"sell.?bid", r"offer.?bid"),
}


def _match_canonical_column(raw_col: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", str(raw_col)).strip().lower()
    for canonical, patterns in _COLUMN_PATTERNS.items():
        if any(re.search(pat, cleaned) for pat in patterns):
            return canonical
    return None


def _find_header_row_index(rows: Iterable[Iterable[object]]) -> int:
    for idx, row in enumerate(rows):
        matched = {
            _match_canonical_column(str(val))
            for val in row
            if val is not None and str(val).strip() != ""
        }
        matched.discard(None)
        if "mcp" in matched and ("date" in matched or "time_block" in matched or "hour" in matched):
            return idx
    return 0


def _read_tabular_with_header_detection(path: Path) -> pd.DataFrame:
    """Read an IEX CSV or Excel export, scanning the first 15 rows for the true header."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            preview_rows = [row for _, row in zip(range(15), reader)]
        header_row = _find_header_row_index(preview_rows)
        return pd.read_csv(path, skiprows=header_row)
    if suffix in {".xlsx", ".xls"}:
        preview = pd.read_excel(path, header=None, nrows=15)
        preview_rows = [
            [None if pd.isna(v) else v for v in row]
            for _, row in preview.iterrows()
        ]
        header_row = _find_header_row_index(preview_rows)
        return pd.read_excel(path, header=header_row)
    raise ValueError(f"Unsupported IEX file extension: {path.suffix}")


def _parse_block_start_minutes(series: pd.Series) -> pd.Series:
    """Convert IEX time block strings ('00:00 - 00:15') or block indices (1..96) to minutes."""
    as_str = series.astype(str).str.strip()

    # Pattern 1: HH:MM - HH:MM (take the start time)
    hhmm = as_str.str.extract(r"^(\d{1,2}):(\d{2})")
    has_hhmm = hhmm[0].notna() & hhmm[1].notna()

    minutes = pd.Series(np.nan, index=series.index, dtype="float64")
    if has_hhmm.any():
        hrs = pd.to_numeric(hhmm.loc[has_hhmm, 0], errors="coerce")
        mins = pd.to_numeric(hhmm.loc[has_hhmm, 1], errors="coerce")
        minutes.loc[has_hhmm] = hrs * 60 + mins

    # Pattern 2: integer block 1..96
    missing = minutes.isna()
    if missing.any():
        block_num = pd.to_numeric(as_str.loc[missing], errors="coerce")
        valid_idx = block_num.index[block_num.between(1, 96)]
        minutes.loc[valid_idx] = (block_num.loc[valid_idx] - 1) * 15

    return minutes


def normalize_iex_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw IEX export columns and construct clean IST timestamps."""
    rename_map: dict[str, str] = {}
    seen_targets: set[str] = set()
    for col in raw_df.columns:
        canonical = _match_canonical_column(str(col))
        if canonical and canonical not in seen_targets:
            rename_map[col] = canonical
            seen_targets.add(canonical)

    df = raw_df.rename(columns=rename_map).copy()
    if "mcp" not in df.columns:
        raise ValueError(
            f"Could not find an MCP column in raw IEX columns: {list(raw_df.columns)}"
        )

    # Drop completely empty / summary footer rows where MCP is non-numeric
    df["mcp"] = pd.to_numeric(
        df["mcp"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    df = df.dropna(subset=["mcp"]).copy()

    if "date" in df.columns:
        # IEX Excel exports frequently merge Date cells, leaving NaNs on blocks 2..96
        df["date"] = df["date"].ffill()
        parsed_date = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        df = df.loc[parsed_date.notna()].copy()
        parsed_date = parsed_date.loc[df.index]
    else:
        raise ValueError("Raw IEX export must contain a Date column.")

    if "time_block" in df.columns:
        offset_minutes = _parse_block_start_minutes(df["time_block"])
    elif "hour" in df.columns:
        hr = pd.to_numeric(df["hour"], errors="coerce")
        # IEX hours are commonly 1..24; convert 1..24 -> 0..23 if max > 23 and min >= 1
        if hr.min() >= 1 and hr.max() == 24:
            hr = hr - 1
        offset_minutes = hr * 60
    else:
        # Fallback: infer 15-min block order within each date
        offset_minutes = df.groupby(parsed_date).cumcount() * 15

    valid_mask = offset_minutes.notna()
    df = df.loc[valid_mask].copy()
    df["timestamp"] = parsed_date.loc[valid_mask] + pd.to_timedelta(
        offset_minutes.loc[valid_mask], unit="m"
    )

    numeric_cols = ["mcp", "mcv_mw", "purchase_bid_mw", "sell_bid_mw"]
    keep_cols = ["timestamp"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            )
            keep_cols.append(col)

    df = (
        df[keep_cols]
        .dropna(subset=["timestamp", "mcp"])
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return df


def load_iex_files(paths: Iterable[Path]) -> pd.DataFrame:
    """Load and concatenate multiple IEX DAM CSV/Excel files."""
    frames: list[pd.DataFrame] = []
    for path in sorted(paths):
        raw_df = _read_tabular_with_header_detection(path)
        frames.append(normalize_iex_dataframe(raw_df))

    if not frames:
        raise FileNotFoundError("No valid IEX CSV/Excel files provided.")

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return combined


def resample_to_hourly(df_blocks: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 15-minute (or already hourly) IEX data into hourly blocks + OHLC stats."""
    df = df_blocks.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")

    agg_spec: dict[str, tuple[str, str]] = {
        "mcp": ("mcp", "mean"),
        "mcp_open": ("mcp", "first"),
        "mcp_high": ("mcp", "max"),
        "mcp_low": ("mcp", "min"),
        "mcp_close": ("mcp", "last"),
        "block_count": ("mcp", "count"),
    }
    for optional_col in ("mcv_mw", "purchase_bid_mw", "sell_bid_mw"):
        if optional_col in df.columns:
            agg_spec[optional_col] = (optional_col, "mean")

    hourly = df.resample("1h").agg(**agg_spec).dropna(subset=["mcp"]).reset_index()
    hourly["is_synthetic"] = bool(df_blocks.get("is_synthetic", pd.Series([False])).iloc[0])
    return hourly


def generate_synthetic_iex_data(
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    weather_hourly: pd.DataFrame | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic 15-minute IEX DAM data (96 blocks/day) for testing & prototyping.

    Models Indian power market dynamics:
    - Morning industrial/commercial ramp (07:00-10:00)
    - Midday solar duck-curve softening (11:00-15:00)
    - Evening lighting/AC peak (18:00-22:00)
    - Weekend industrial demand dip
    - Temperature-driven AC spikes when `weather_hourly` is provided
    - CERC DAM price ceiling (Rs 10,000/MWh) and floor (Rs 0/MWh)
    """
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start_date).floor("D")
    end_ts = pd.Timestamp(end_date).floor("D") + pd.Timedelta(hours=23, minutes=45)
    timestamps = pd.date_range(start_ts, end_ts, freq="15min")

    hours = timestamps.hour + timestamps.minute / 60.0
    dow = timestamps.dayofweek
    doy = timestamps.dayofyear

    # Base Indian DAM price profile (Rs/MWh): ~3,200 night, ~4,800 morning, ~3,900 solar dip, ~6,200 evening
    diurnal = (
        3900.0
        - 700.0 * np.exp(-0.5 * ((hours - 3.5) / 2.2) ** 2)
        + 900.0 * np.exp(-0.5 * ((hours - 9.0) / 1.8) ** 2)
        - 650.0 * np.exp(-0.5 * ((hours - 13.5) / 1.7) ** 2)
        + 2150.0 * np.exp(-0.5 * ((hours - 20.0) / 2.2) ** 2)
    )

    weekend_adj = np.where(dow >= 5, -350.0, 0.0)
    seasonal_adj = 450.0 * np.sin(2.0 * np.pi * (doy - 80) / 365.25)

    weather_adj = np.zeros(len(timestamps), dtype="float64")
    if weather_hourly is not None and not weather_hourly.empty:
        w = weather_hourly[["timestamp", "temp_weighted", "solar_rad_weighted"]].copy()
        w["timestamp"] = pd.to_datetime(w["timestamp"])
        base = pd.DataFrame({"hour_ts": timestamps.floor("h")}).merge(
            w, left_on="hour_ts", right_on="timestamp", how="left"
        )
        temp = base["temp_weighted"].ffill().bfill().fillna(28.0).to_numpy()
        solar = base["solar_rad_weighted"].ffill().bfill().fillna(200.0).to_numpy()
        # Cooling load nonlinear spike above 28 C + solar suppression during midday
        weather_adj = 120.0 * np.maximum(temp - 27.0, 0.0) ** 1.3 - 0.55 * solar

    # Autocorrelated stochastic noise + occasional scarcity spikes
    ar_noise = np.zeros(len(timestamps), dtype="float64")
    innovations = rng.normal(0.0, 180.0, size=len(timestamps))
    for i in range(1, len(timestamps)):
        ar_noise[i] = 0.85 * ar_noise[i - 1] + innovations[i]

    spike_mask = (hours >= 18.0) & (hours <= 22.5) & (rng.random(len(timestamps)) < 0.03)
    spikes = np.where(spike_mask, rng.uniform(1200.0, 3200.0, size=len(timestamps)), 0.0)

    mcp = np.clip(diurnal + weekend_adj + seasonal_adj + weather_adj + ar_noise + spikes, 400.0, 10000.0)

    # Cleared volume (MCV in MW) roughly correlates with demand and price
    mcv_mw = np.clip(
        6800.0
        + 0.42 * (mcp - 4000.0)
        + 600.0 * np.sin(2.0 * np.pi * (hours - 7.0) / 24.0)
        + rng.normal(0.0, 260.0, size=len(timestamps)),
        2500.0,
        14000.0,
    )
    purchase_bid_mw = mcv_mw * rng.uniform(1.15, 1.55, size=len(timestamps))
    sell_bid_mw = mcv_mw * rng.uniform(1.10, 1.45, size=len(timestamps))

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "mcp": np.round(mcp, 2),
            "mcv_mw": np.round(mcv_mw, 2),
            "purchase_bid_mw": np.round(purchase_bid_mw, 2),
            "sell_bid_mw": np.round(sell_bid_mw, 2),
            "is_synthetic": True,
        }
    )


def run_iex_ingestion(
    raw_dir: Path = RAW_DATA_DIR,
    start_date: str | None = None,
    end_date: str | None = None,
    weather_hourly: pd.DataFrame | None = None,
    force_synthetic: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load real IEX files from `raw_dir` (or generate synthetic sample) and save Parquet files."""
    ensure_data_dirs()
    candidate_files = [
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    ]

    if candidate_files and not force_synthetic:
        df_15min = load_iex_files(candidate_files)
        df_15min["is_synthetic"] = False
    else:
        if end_date is None:
            end_ts = pd.Timestamp.today().floor("D") - pd.Timedelta(days=5)
        else:
            end_ts = pd.Timestamp(end_date)
        if start_date is None:
            start_ts = end_ts - pd.Timedelta(days=89)
        else:
            start_ts = pd.Timestamp(start_date)
        df_15min = generate_synthetic_iex_data(
            start_date=start_ts,
            end_date=end_ts,
            weather_hourly=weather_hourly,
        )

    df_hourly = resample_to_hourly(df_15min)
    df_15min.to_parquet(IEX_15MIN_PARQUET, index=False)
    df_hourly.to_parquet(IEX_HOURLY_PARQUET, index=False)
    return df_15min, df_hourly


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest IEX DAM data into Parquet.")
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD (for synthetic fallback)")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD (for synthetic fallback)")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic IEX sample generation")
    args = parser.parse_args()

    df_15min, df_hourly = run_iex_ingestion(
        start_date=args.start_date,
        end_date=args.end_date,
        force_synthetic=args.synthetic,
    )
    source_label = "synthetic sample" if df_hourly["is_synthetic"].iloc[0] else "raw IEX files"
    print(
        f"Saved {len(df_15min)} 15-min rows -> {IEX_15MIN_PARQUET} and "
        f"{len(df_hourly)} hourly rows -> {IEX_HOURLY_PARQUET} ({source_label})"
    )


if __name__ == "__main__":
    main()
