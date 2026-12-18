"""Phase 4: Deterministic trading signal engine + grounded LLM reasoning layer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.models.benchmark import BENCHMARK_JSON, DEFAULT_MODEL_FILES
from src.utils.config import FEATURES_HOURLY_PARQUET, PROCESSED_DATA_DIR

TRADER_SIGNALS_PARQUET = PROCESSED_DATA_DIR / "trader_signals.parquet"
TRADER_BRIEF_JSON = PROCESSED_DATA_DIR / "trader_brief.json"

_EXTRA_MODEL_FILES: dict[str, str] = {
    **DEFAULT_MODEL_FILES,
    "Ensemble (Inv-MAE)": "preds_ensemble.parquet",
}


def resolve_winner_prediction_path(
    processed_dir: Path = PROCESSED_DATA_DIR,
    benchmark_json: Path = BENCHMARK_JSON,
) -> tuple[str, Path, dict]:
    """Read `benchmark_results.json` and resolve the winning model's prediction Parquet."""
    if not benchmark_json.exists():
        raise FileNotFoundError(
            f"{benchmark_json} not found. Run `python -m src.models.benchmark` first."
        )
    benchmark = json.loads(benchmark_json.read_text(encoding="utf-8"))
    winner = str(benchmark["winner_model"])
    filename = _EXTRA_MODEL_FILES.get(winner)
    if not filename:
        raise ValueError(f"Unknown winner_model '{winner}' in {benchmark_json}")
    pred_path = processed_dir / filename
    if not pred_path.exists():
        raise FileNotFoundError(f"Winning prediction file missing: {pred_path}")
    return winner, pred_path, benchmark


def load_winning_forecast(
    processed_dir: Path = PROCESSED_DATA_DIR,
    features_path: Path = FEATURES_HOURLY_PARQUET,
    benchmark_json: Path = BENCHMARK_JSON,
) -> tuple[str, pd.DataFrame, pd.DataFrame, dict]:
    """Load the winning model predictions merged with causal weather/news/lag context."""
    winner, pred_path, benchmark = resolve_winner_prediction_path(
        processed_dir=processed_dir,
        benchmark_json=benchmark_json,
    )
    preds = pd.read_parquet(pred_path)
    preds["timestamp"] = pd.to_datetime(preds["timestamp"])
    preds = preds.sort_values("timestamp").reset_index(drop=True)

    features = pd.read_parquet(features_path)
    features["timestamp"] = pd.to_datetime(features["timestamp"])
    features = features.sort_values("timestamp").reset_index(drop=True)

    context_cols = [
        c
        for c in (
            "timestamp",
            "temp_weighted",
            "temp_max_india",
            "cooling_degree_hours",
            "sentiment_score",
            "supply_risk_flag",
            "headline_summary",
            "mcp_lag_24h",
            "mcp_roll_mean_7d",
            "is_holiday",
            "is_weekend",
        )
        if c in features.columns
    ]
    merged = preds.merge(features[context_cols], on="timestamp", how="left")
    return winner, merged, features, benchmark


def compute_historical_thresholds(
    features_df: pd.DataFrame,
    test_start_ts: pd.Timestamp,
    spike_threshold: float = 6000.0,
    lookback_hours: int = 168,
) -> dict[str, float]:
    """Compute 25th/75th percentile thresholds strictly from pre-test historical prices."""
    hist = features_df[features_df["timestamp"] < pd.Timestamp(test_start_ts)].sort_values("timestamp")
    if hist.empty:
        raise ValueError("No pre-test historical rows available to compute rolling thresholds.")

    recent = hist.tail(lookback_hours)
    prices = recent["mcp"].dropna().to_numpy(dtype="float64")
    if prices.size == 0:
        raise ValueError("Historical pre-test window has no valid MCP values.")

    p25 = float(np.percentile(prices, 25))
    p75 = float(np.percentile(prices, 75))
    mean_7d = float(np.mean(prices))
    return {
        "p25": round(p25, 2),
        "p75": round(p75, 2),
        "mean_7d": round(mean_7d, 2),
        "spike_threshold": float(spike_threshold),
        "lookback_hours": int(len(recent)),
    }


def assign_trading_signals(
    forecast_df: pd.DataFrame,
    thresholds: dict[str, float],
    flat_band_inr: float = 75.0,
) -> pd.DataFrame:
    """Deterministically assign BUY / SELL / WAIT, UP / DOWN / FLAT, confidence, and rationale."""
    df = forecast_df.copy().sort_values("timestamp").reset_index(drop=True)
    p25 = float(thresholds["p25"])
    p75 = float(thresholds["p75"])
    spike_thr = float(thresholds["spike_threshold"])

    y_pred = df["y_pred"].to_numpy(dtype="float64")

    # Reference baseline for price direction (same hour yesterday if present, else prior hour)
    if "mcp_lag_24h" in df.columns and df["mcp_lag_24h"].notna().any():
        ref_price = df["mcp_lag_24h"].ffill().bfill().to_numpy(dtype="float64")
    else:
        ref_price = df["y_pred"].shift(1).bfill().to_numpy(dtype="float64")

    delta = y_pred - ref_price
    direction = np.where(
        delta > flat_band_inr,
        "UP",
        np.where(delta < -flat_band_inr, "DOWN", "FLAT"),
    )

    signals: list[str] = []
    confidences: list[str] = []
    rationales: list[str] = []

    for idx, price in enumerate(y_pred):
        hr = pd.Timestamp(df.loc[idx, "timestamp"]).strftime("%H:%M")
        dir_label = str(direction[idx])
        temp = df.loc[idx, "temp_weighted"] if "temp_weighted" in df.columns else np.nan
        risk = int(df.loc[idx, "supply_risk_flag"]) if "supply_risk_flag" in df.columns and pd.notna(df.loc[idx, "supply_risk_flag"]) else 0

        if price >= spike_thr or price >= p75:
            signal = "SELL"
            margin = max(price - p75, price - spike_thr)
            conf = "HIGH" if (price >= spike_thr or margin >= 350.0 or risk == 1) else "MEDIUM"
            reason = (
                f"{hr} IST predicted at Rs {price:,.0f}/MWh (above 75th pct Rs {p75:,.0f})"
                + ("; grid supply risk flagged." if risk == 1 else "; peak pricing tier—favorable for generators or load shifting.")
            )
        elif price <= p25:
            signal = "BUY"
            margin = p25 - price
            conf = "HIGH" if margin >= 300.0 else "MEDIUM"
            temp_note = f" (weighted temp {temp:.1f} C)" if pd.notna(temp) else ""
            reason = (
                f"{hr} IST predicted at Rs {price:,.0f}/MWh (below 25th pct Rs {p25:,.0f}){temp_note}; "
                "favorable procurement window."
            )
        else:
            signal = "WAIT"
            dist_edge = min(abs(price - p25), abs(p75 - price))
            conf = "LOW" if dist_edge < 120.0 else "MEDIUM"
            reason = (
                f"{hr} IST predicted at Rs {price:,.0f}/MWh (within Rs {p25:,.0f}-Rs {p75:,.0f} neutral band, "
                f"direction {dir_label}); hold standard schedule."
            )

        signals.append(signal)
        confidences.append(conf)
        rationales.append(reason)

    df["ref_price_24h"] = np.round(ref_price, 2)
    df["delta_vs_ref"] = np.round(delta, 2)
    df["direction"] = direction
    df["signal"] = signals
    df["confidence"] = confidences
    df["rationale"] = rationales
    return df


def _build_deterministic_brief(
    focus_df: pd.DataFrame,
    full_df: pd.DataFrame,
    winner_model: str,
    thresholds: dict[str, float],
) -> dict:
    """Create a grounded, deterministic executive brief when no LLM API key is configured."""
    focus_date = pd.Timestamp(focus_df["timestamp"].iloc[0]).strftime("%Y-%m-%d")
    peak_row = focus_df.loc[focus_df["y_pred"].idxmax()]
    trough_row = focus_df.loc[focus_df["y_pred"].idxmin()]

    buy_hours = [pd.Timestamp(t).strftime("%H:%M") for t in focus_df.loc[focus_df["signal"] == "BUY", "timestamp"]]
    sell_hours = [pd.Timestamp(t).strftime("%H:%M") for t in focus_df.loc[focus_df["signal"] == "SELL", "timestamp"]]

    temp_note = ""
    if "temp_max_india" in focus_df.columns and focus_df["temp_max_india"].notna().any():
        max_t = float(focus_df["temp_max_india"].max())
        min_t = float(focus_df["temp_weighted"].min()) if "temp_weighted" in focus_df.columns else max_t
        temp_note = f"Load-center temperatures range from {min_t:.1f} C (weighted) up to {max_t:.1f} C peak."

    risk_rows = focus_df[focus_df.get("supply_risk_flag", 0) == 1] if "supply_risk_flag" in focus_df.columns else pd.DataFrame()
    risk_summary = (
        str(risk_rows["headline_summary"].iloc[0])
        if not risk_rows.empty and "headline_summary" in risk_rows.columns
        else "No acute supply-shortage alerts active for this delivery day."
    )

    if len(sell_hours) > len(buy_hours) + 2:
        bias = "BULLISH_PRICE"
    elif len(buy_hours) > len(sell_hours) + 2:
        bias = "BEARISH_PRICE"
    else:
        bias = "NEUTRAL"

    peak_ts = pd.Timestamp(peak_row["timestamp"]).strftime("%H:%M")
    trough_ts = pd.Timestamp(trough_row["timestamp"]).strftime("%H:%M")

    exec_summary = (
        f"Using {winner_model}, next-24h MCP on {focus_date} averages Rs {focus_df['y_pred'].mean():,.0f}/MWh, "
        f"peaking at Rs {peak_row['y_pred']:,.0f}/MWh ({peak_ts} IST) and dipping to "
        f"Rs {trough_row['y_pred']:,.0f}/MWh ({trough_ts} IST). "
        f"Signal split: {len(buy_hours)} BUY, {len(sell_hours)} SELL, "
        f"{int((focus_df['signal'] == 'WAIT').sum())} WAIT blocks."
    )

    key_drivers = [
        f"Peak block at {peak_ts} IST (Rs {peak_row['y_pred']:,.0f}/MWh) vs. 7-day pre-test 75th pct Rs {thresholds['p75']:,.0f}/MWh.",
        f"Trough block at {trough_ts} IST (Rs {trough_row['y_pred']:,.0f}/MWh) vs. 25th pct Rs {thresholds['p25']:,.0f}/MWh.",
        temp_note or "Diurnal load shape and 24h/168h lagged price momentum drive intra-day spreads.",
    ]

    actions = [
        (
            f"Procure / charge flexible load during BUY windows: {', '.join(buy_hours[:6])}"
            + ("..." if len(buy_hours) > 6 else ".")
            if buy_hours
            else "No sub-25th percentile BUY blocks detected; procure base volume at flat-band hours."
        ),
        (
            f"Schedule merchant sales or curtail discretionary load during SELL windows: {', '.join(sell_hours[:6])}"
            + ("..." if len(sell_hours) > 6 else ".")
            if sell_hours
            else "No extreme spike SELL blocks above threshold; monitor evening ramp closely."
        ),
        f"Grid event check: {risk_summary}",
    ]

    return {
        "focus_date": focus_date,
        "winner_model": winner_model,
        "generation_mode": "deterministic",
        "market_bias": bias,
        "executive_summary": exec_summary,
        "peak_block": {"time": peak_ts, "price_inr_mwh": round(float(peak_row["y_pred"]), 2)},
        "trough_block": {"time": trough_ts, "price_inr_mwh": round(float(trough_row["y_pred"]), 2)},
        "focus_signal_counts": {
            "BUY": len(buy_hours),
            "SELL": len(sell_hours),
            "WAIT": int((focus_df["signal"] == "WAIT").sum()),
        },
        "window_signal_counts": {
            "BUY": int((full_df["signal"] == "BUY").sum()),
            "SELL": int((full_df["signal"] == "SELL").sum()),
            "WAIT": int((full_df["signal"] == "WAIT").sum()),
        },
        "thresholds": thresholds,
        "buy_hours": buy_hours,
        "sell_hours": sell_hours,
        "key_drivers": key_drivers,
        "recommended_actions": actions,
        "news_alert": risk_summary,
    }


def _refine_brief_with_llm(base_brief: dict, focus_df: pd.DataFrame) -> dict:
    """Optionally enrich `executive_summary`, `key_drivers`, and `recommended_actions` via Groq or Gemini."""
    load_dotenv()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not groq_key and not gemini_key:
        return base_brief

    block_lines = [
        f"{pd.Timestamp(r.timestamp).strftime('%H:%M')} | Rs {r.y_pred:.0f}/MWh | {r.signal} | {r.direction}"
        for r in focus_df.itertuples(index=False)
    ]
    prompt = (
        "You are an Indian power-market Day-Ahead (IEX DAM) trading desk analyst.\n"
        "Given these grounded forecast metrics and block signals, return STRICT JSON with keys:\n"
        '  "market_bias" ("BULLISH_PRICE" | "BEARISH_PRICE" | "NEUTRAL"),\n'
        '  "executive_summary" (2 crisp sentences),\n'
        '  "key_drivers" (list of 3 short strings),\n'
        '  "recommended_actions" (list of 3 short actionable strings for DISCOMs/generators).\n\n'
        f"Context: {json.dumps({k: base_brief[k] for k in ('focus_date', 'winner_model', 'peak_block', 'trough_block', 'thresholds', 'news_alert')})}\n"
        "Hourly Blocks:\n" + "\n".join(block_lines)
    )

    parsed: dict | None = None
    mode = base_brief["generation_mode"]

    if groq_key:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.15,
                },
                timeout=20,
            )
            resp.raise_for_status()
            parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
            mode = "groq_llama_3.3_70b"
        except Exception:
            parsed = None

    if parsed is None and gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}"
            resp = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.15},
                },
                timeout=20,
            )
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            mode = "gemini_2.5_flash"
        except Exception:
            parsed = None

    if not parsed:
        return base_brief

    enriched = dict(base_brief)
    enriched["generation_mode"] = mode
    for key in ("market_bias", "executive_summary", "key_drivers", "recommended_actions"):
        if key in parsed and parsed[key]:
            enriched[key] = parsed[key]
    return enriched


def generate_trader_brief(
    signals_df: pd.DataFrame,
    winner_model: str,
    thresholds: dict[str, float],
    use_llm: bool = True,
) -> dict:
    """Build the next-24h structured trading brief (LLM-enriched when API key is set)."""
    focus_df = signals_df.tail(min(24, len(signals_df))).copy().reset_index(drop=True)
    brief = _build_deterministic_brief(
        focus_df=focus_df,
        full_df=signals_df,
        winner_model=winner_model,
        thresholds=thresholds,
    )
    if use_llm:
        brief = _refine_brief_with_llm(brief, focus_df)
    return brief


def run_trader_agent(
    processed_dir: Path = PROCESSED_DATA_DIR,
    features_path: Path = FEATURES_HOURLY_PARQUET,
    benchmark_json: Path = BENCHMARK_JSON,
    signals_output: Path = TRADER_SIGNALS_PARQUET,
    brief_output: Path = TRADER_BRIEF_JSON,
    spike_threshold: float = 6000.0,
    use_llm: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Run the full Phase 4 AI Trader Agent pipeline and persist signals + brief."""
    winner, merged_df, features_df, _ = load_winning_forecast(
        processed_dir=processed_dir,
        features_path=features_path,
        benchmark_json=benchmark_json,
    )
    test_start_ts = pd.Timestamp(merged_df["timestamp"].min())
    thresholds = compute_historical_thresholds(
        features_df=features_df,
        test_start_ts=test_start_ts,
        spike_threshold=spike_threshold,
    )
    signals_df = assign_trading_signals(merged_df, thresholds=thresholds)
    brief = generate_trader_brief(
        signals_df=signals_df,
        winner_model=winner,
        thresholds=thresholds,
        use_llm=use_llm,
    )

    signals_output.parent.mkdir(parents=True, exist_ok=True)
    signals_df.to_parquet(signals_output, index=False)
    brief_output.write_text(json.dumps(brief, indent=2), encoding="utf-8")
    return signals_df, brief


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 AI Trader Agent.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--spike-threshold", type=float, default=6000.0)
    parser.add_argument("--no-llm", action="store_true", help="Force offline deterministic brief")
    args = parser.parse_args()

    signals_df, brief = run_trader_agent(
        processed_dir=args.processed_dir,
        features_path=args.processed_dir / "features_hourly.parquet",
        benchmark_json=args.processed_dir / "benchmark_results.json",
        signals_output=args.processed_dir / "trader_signals.parquet",
        brief_output=args.processed_dir / "trader_brief.json",
        spike_threshold=args.spike_threshold,
        use_llm=not args.no_llm,
    )
    print(
        f"Trader Agent complete ({brief['generation_mode']}) using {brief['winner_model']} | "
        f"{len(signals_df)} blocks -> {brief['window_signal_counts']}"
    )
    print(f"Focus Day ({brief['focus_date']}): {brief['executive_summary']}")


if __name__ == "__main__":
    main()
