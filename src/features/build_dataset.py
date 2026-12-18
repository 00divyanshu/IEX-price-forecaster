"""Build the unified hourly Parquet dataset for IEX DAM price forecasting."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.features.seasonality import build_all_temporal_features
from src.ingestion.iex_loader import load_iex_files, resample_to_hourly, run_iex_ingestion
from src.ingestion.news_scraper import aggregate_daily_news, fetch_news_signals
from src.ingestion.weather_api import fetch_weather_history
from src.utils.config import (
    FEATURES_HOURLY_PARQUET,
    NEWS_SIGNALS_PARQUET,
    RAW_DATA_DIR,
    WEATHER_HOURLY_PARQUET,
    ensure_data_dirs,
)


def merge_feature_sources(
    iex_hourly: pd.DataFrame,
    weather_hourly: pd.DataFrame | None = None,
    news_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge hourly IEX data, hourly weather, daily news signals, and temporal features."""
    df = iex_hourly.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if weather_hourly is not None and not weather_hourly.empty:
        w = weather_hourly.copy()
        w["timestamp"] = pd.to_datetime(w["timestamp"])
        df = df.merge(w, on="timestamp", how="left")

    if news_daily is not None and not news_daily.empty:
        n = news_daily.copy()
        n["date"] = pd.to_datetime(n["date"]).dt.normalize()
        df["date"] = df["timestamp"].dt.normalize()
        df = df.merge(
            n[["date", "sentiment_score", "supply_risk_flag", "article_count", "headline_summary"]],
            on="date",
            how="left",
        )
        df = df.drop(columns=["date"])
        df["sentiment_score"] = df["sentiment_score"].fillna(0.0)
        df["supply_risk_flag"] = df["supply_risk_flag"].fillna(0).astype("int8")
        df["article_count"] = df["article_count"].fillna(0).astype("int32")
        df["headline_summary"] = df["headline_summary"].fillna("No major grid alerts reported.")

    df = build_all_temporal_features(df)
    return df


def build_dataset(
    start_date: str | None = None,
    end_date: str | None = None,
    days: int = 90,
    force_synthetic: bool = False,
    skip_weather: bool = False,
    skip_news: bool = False,
    use_llm_news: bool = False,
    output_path: Path = FEATURES_HOURLY_PARQUET,
) -> pd.DataFrame:
    """Run the full Phase 2 ingestion + feature assembly pipeline."""
    ensure_data_dirs()

    raw_files = [
        p
        for p in RAW_DATA_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
    ]

    if raw_files and not force_synthetic:
        raw_15min = load_iex_files(raw_files)
        raw_hourly = resample_to_hourly(raw_15min)
        inferred_start = raw_hourly["timestamp"].min().date().isoformat()
        inferred_end = raw_hourly["timestamp"].max().date().isoformat()
        eff_start = start_date or inferred_start
        eff_end = end_date or inferred_end
    else:
        end_dt = pd.Timestamp(end_date).date() if end_date else (date.today() - timedelta(days=5))
        start_dt = pd.Timestamp(start_date).date() if start_date else (end_dt - timedelta(days=days - 1))
        eff_start = start_dt.isoformat()
        eff_end = end_dt.isoformat()

    weather_df: pd.DataFrame | None = None
    if skip_weather and WEATHER_HOURLY_PARQUET.exists():
        weather_df = pd.read_parquet(WEATHER_HOURLY_PARQUET)
    elif not skip_weather:
        weather_df = fetch_weather_history(start_date=eff_start, end_date=eff_end)

    _, iex_hourly = run_iex_ingestion(
        raw_dir=RAW_DATA_DIR,
        start_date=eff_start,
        end_date=eff_end,
        weather_hourly=weather_df,
        force_synthetic=force_synthetic,
    )

    news_df: pd.DataFrame | None = None
    if skip_news and NEWS_SIGNALS_PARQUET.exists():
        news_df = pd.read_parquet(NEWS_SIGNALS_PARQUET)
    elif not skip_news:
        news_df = fetch_news_signals(start_date=eff_start, end_date=eff_end, use_llm=use_llm_news)
    else:
        news_df = aggregate_daily_news([], start_date=eff_start, end_date=eff_end)

    features_df = merge_feature_sources(
        iex_hourly=iex_hourly,
        weather_hourly=weather_df,
        news_daily=news_df,
    )
    features_df.to_parquet(output_path, index=False)
    return features_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified IEX hourly feature dataset.")
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=90, help="Lookback days when start-date is omitted")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic IEX price generation")
    parser.add_argument("--skip-weather", action="store_true", help="Use cached weather Parquet if available")
    parser.add_argument("--skip-news", action="store_true", help="Skip live news fetch")
    parser.add_argument("--use-llm-news", action="store_true", help="Score news with GROQ_API_KEY if set")
    args = parser.parse_args()

    df = build_dataset(
        start_date=args.start_date,
        end_date=args.end_date,
        days=args.days,
        force_synthetic=args.synthetic,
        skip_weather=args.skip_weather,
        skip_news=args.skip_news,
        use_llm_news=args.use_llm_news,
    )
    print(
        f"Built {FEATURES_HOURLY_PARQUET} with {len(df)} rows x {df.shape[1]} columns "
        f"({df['timestamp'].min()} -> {df['timestamp'].max()})"
    )


if __name__ == "__main__":
    main()
