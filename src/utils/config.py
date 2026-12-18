"""Centralized configuration, paths, and domain constants for IEX DAM forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

IST_TIMEZONE = "Asia/Kolkata"

# Default processed output paths
IEX_15MIN_PARQUET = PROCESSED_DATA_DIR / "iex_dam_15min.parquet"
IEX_HOURLY_PARQUET = PROCESSED_DATA_DIR / "iex_dam_hourly.parquet"
WEATHER_RAW_JSON = RAW_DATA_DIR / "weather_india.json"
WEATHER_HOURLY_PARQUET = PROCESSED_DATA_DIR / "weather_hourly.parquet"
NEWS_SIGNALS_PARQUET = PROCESSED_DATA_DIR / "news_signals.parquet"
FEATURES_HOURLY_PARQUET = PROCESSED_DATA_DIR / "features_hourly.parquet"


@dataclass(frozen=True)
class LoadCenter:
    """Representative Indian regional load center for weather aggregation."""

    name: str
    latitude: float
    longitude: float
    weight: float


DEFAULT_LOAD_CENTERS: tuple[LoadCenter, ...] = (
    LoadCenter(name="delhi", latitude=28.6139, longitude=77.2090, weight=0.35),
    LoadCenter(name="mumbai", latitude=19.0760, longitude=72.8777, weight=0.25),
    LoadCenter(name="bengaluru", latitude=12.9716, longitude=77.5946, weight=0.20),
    LoadCenter(name="kolkata", latitude=22.5726, longitude=88.3639, weight=0.20),
)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "wind_speed_10m",
)


def ensure_data_dirs() -> None:
    """Ensure raw and processed data directories exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
