"""Open-Meteo historical hourly weather ingestion for Indian power load centers."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.utils.config import (
    DEFAULT_LOAD_CENTERS,
    IST_TIMEZONE,
    OPEN_METEO_ARCHIVE_URL,
    WEATHER_HOURLY_PARQUET,
    WEATHER_RAW_JSON,
    WEATHER_VARIABLES,
    LoadCenter,
    ensure_data_dirs,
)

# Short column prefixes for clean feature tables
_VAR_SHORT_NAMES: dict[str, str] = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "shortwave_radiation": "solar_rad",
    "wind_speed_10m": "wind_speed",
}


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _fetch_city_weather(
    session: requests.Session,
    center: LoadCenter,
    start_date: str,
    end_date: str,
    variables: Sequence[str] = WEATHER_VARIABLES,
    timeout: int = 30,
) -> dict:
    params = {
        "latitude": center.latitude,
        "longitude": center.longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(variables),
        "timezone": IST_TIMEZONE,
    }
    resp = session.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def parse_open_meteo_payloads(
    payloads: dict[str, dict],
    load_centers: Sequence[LoadCenter] = DEFAULT_LOAD_CENTERS,
) -> pd.DataFrame:
    """Parse per-city Open-Meteo JSON payloads into one clean hourly DataFrame."""
    city_frames: list[pd.DataFrame] = []
    weights = {c.name: c.weight for c in load_centers}

    for city_name, payload in payloads.items():
        hourly = payload.get("hourly", {})
        if "time" not in hourly:
            raise ValueError(f"Missing 'hourly.time' in Open-Meteo payload for {city_name}")

        frame = pd.DataFrame({"timestamp": pd.to_datetime(hourly["time"])})
        for api_var, short_name in _VAR_SHORT_NAMES.items():
            if api_var in hourly:
                frame[f"{short_name}_{city_name}"] = pd.to_numeric(
                    hourly[api_var], errors="coerce"
                )
        city_frames.append(frame.set_index("timestamp"))

    merged = pd.concat(city_frames, axis=1).sort_index()

    # Compute demand-weighted national averages and grid extremes
    total_weight = sum(weights.get(name, 1.0) for name in payloads)
    for short_name in _VAR_SHORT_NAMES.values():
        city_cols = [f"{short_name}_{name}" for name in payloads if f"{short_name}_{name}" in merged.columns]
        if not city_cols:
            continue

        weighted_sum = pd.Series(0.0, index=merged.index)
        for name in payloads:
            col = f"{short_name}_{name}"
            if col in merged.columns:
                weighted_sum = weighted_sum + merged[col] * (weights.get(name, 1.0) / total_weight)
        merged[f"{short_name}_weighted"] = weighted_sum

    temp_cols = [f"temp_{name}" for name in payloads if f"temp_{name}" in merged.columns]
    if temp_cols:
        merged["temp_max_india"] = merged[temp_cols].max(axis=1)
        merged["temp_min_india"] = merged[temp_cols].min(axis=1)
        # Cooling degree hours above 24 C (proxy for AC demand surge)
        merged["cooling_degree_hours"] = (merged["temp_max_india"] - 24.0).clip(lower=0.0)

    return merged.reset_index()


def fetch_weather_history(
    start_date: str,
    end_date: str,
    load_centers: Sequence[LoadCenter] = DEFAULT_LOAD_CENTERS,
    raw_json_path: Path = WEATHER_RAW_JSON,
    output_parquet: Path = WEATHER_HOURLY_PARQUET,
) -> pd.DataFrame:
    """Download hourly weather for Indian load centers from Open-Meteo and save Parquet."""
    ensure_data_dirs()
    session = _build_session()
    payloads: dict[str, dict] = {}
    for center in load_centers:
        payloads[center.name] = _fetch_city_weather(
            session=session,
            center=center,
            start_date=start_date,
            end_date=end_date,
        )

    raw_json_path.write_text(json.dumps(payloads, indent=2), encoding="utf-8")
    df = parse_open_meteo_payloads(payloads, load_centers=load_centers)
    df.to_parquet(output_parquet, index=False)
    return df


def main() -> None:
    default_end = date.today() - timedelta(days=5)
    default_start = default_end - timedelta(days=89)

    parser = argparse.ArgumentParser(description="Fetch Open-Meteo hourly weather for India.")
    parser.add_argument("--start-date", type=str, default=default_start.isoformat())
    parser.add_argument("--end-date", type=str, default=default_end.isoformat())
    args = parser.parse_args()

    df = fetch_weather_history(start_date=args.start_date, end_date=args.end_date)
    print(f"Saved {len(df)} hourly weather rows ({args.start_date} to {args.end_date}) -> {WEATHER_HOURLY_PARQUET}")


if __name__ == "__main__":
    main()
