# IEX Price Forecaster — AI-Powered Electricity Market Analytics & Trader Agent

An end-to-end Data Science & AI Engineering platform that forecasts **Indian Energy Exchange (IEX) Day-Ahead Market (DAM)** clearing prices (₹/MWh), benchmarks tabular ML against frontier time-series foundation models, and translates forecasts into actionable **BUY / SELL / WAIT** trading signals via a hybrid AI agent.

> **Note:** Current benchmark metrics reflect a 90-day hourly dataset conditioned on live Open-Meteo weather data and GDELT/RSS energy news. The ingestion pipeline natively supports real IEX DAM CSV/Excel snapshots for drop-in retraining.

---

## Key Features

* **Multi-Source Data Ingestion (`src/ingestion/`, `src/features/`)**
  * Aligns IEX 15-minute/hourly DAM Market Clearing Prices (`mcp`, `mcp_open/high/low/close`, `mcv_mw`), demand-weighted weather from **Open-Meteo** (Delhi, Mumbai, Bengaluru, Kolkata), Indian holiday/cyclical calendar features (`holidays.India()`), and **GDELT / RSS** power-sector news sentiment (`-1` to `+1` + supply-risk flag).
  * Enforces strictly causal lag/rolling features (`shift(24)`) and outputs a unified Parquet feature store (`2,160 rows × 63 columns` on the 90-day build).
* **Zero-Leakage Time-Series Benchmarking (`src/models/`)**
  * Shared chronological split manifest (`1,680` train / `240` validation / `240` test hours) guarantees apples-to-apples evaluation across all models.
  * Local **LightGBM** baseline + Google Colab T4 notebooks for **Google TimesFM 2.5 (200M)** and **Kronos (OHLCV financial foundation model)**.
  * Automatic inverse-MAE weighted ensembling when ≥2 non-naive models are present.
* **Hybrid AI Trader Agent (`src/agent/trader_agent.py`)**
  * Separates math from reasoning: deterministic 7-day pre-test quantile rules (`p25`/`p75` + ₹6,000/MWh spike cap) assign `BUY` / `SELL` / `WAIT` signals and `UP` / `DOWN` / `FLAT` direction tags with no look-ahead bias.
  * Synthesizes forecasts, weather extremes, and news flags into structured executive briefs (`trader_brief.json`) using **Groq / Gemini**, with a deterministic offline fallback.
* **Interactive 3-Tab Streamlit Dashboard (`app.py`)**
  * **Market Overview & Forecast:** Actual vs. predicted MCP curves with toggleable temperature overlays and IST peak/trough KPIs.
  * **Model Benchmark:** Side-by-side MAE/RMSE/MAPE/sMAPE leaderboard and LightGBM feature-importance chart.
  * **AI Trader Desk:** Executive market brief + filterable block-by-block signal table with CSV export.

---

## Current Benchmark Results (Test Window: 2026-12-03 → 2026-12-12, 240h)

| Model | MAE (₹/MWh) | RMSE (₹/MWh) | MAPE | sMAPE |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM (51 causal features)** | **310.07** | **389.57** | **9.10%** | **8.88%** |
| Naive-24h Baseline | 399.43 | 505.82 | 11.88% | 11.47% |
| *TimesFM 2.5 (Colab T4)* | *Pending* | *Pending* | *Pending* | *Pending* |
| *Kronos-small (Colab T4)* | *Pending* | *Pending* | *Pending* | *Pending* |

*(LightGBM reduces test MAE by ~22.4% and RMSE by ~23.0% over the Naive-24h baseline. Validation MAE: 297.82 ₹/MWh at `best_iter=242`.)*

---

## Architecture Flow

```mermaid
flowchart LR
    A["IEX DAM + Open-Meteo + Holidays + News"] --> B["Causal Parquet Feature Store"]
    B --> C["Shared Chronological Split (1680 / 240 / 240)"]
    C --> D["LightGBM (Local)"]
    C --> E["TimesFM 2.5 & Kronos (Colab T4)"]
    D --> F["Benchmark & Inv-MAE Ensemble"]
    E --> F
    F --> G["Quantile Signal Rules + LLM Trader Brief"]
    G --> H["3-Tab Streamlit Dashboard"]
```

## Project Structure

```text
IEX/
├── data/
│   ├── raw/            # Downloaded IEX CSV/Excel snapshots, weather JSON cache
│   └── processed/      # Clean Parquet datasets, predictions, benchmark & trader outputs
├── src/
│   ├── ingestion/      # iex_loader.py, weather_api.py, news_scraper.py
│   ├── features/       # seasonality.py, build_dataset.py
│   ├── models/         # splits.py, baseline_lgbm.py, benchmark.py
│   ├── agent/          # trader_agent.py
│   └── utils/          # config.py, metrics.py
├── notebooks/          # Google Colab T4 notebooks (timesfm_eval.ipynb, kronos_eval.ipynb)
├── tests/              # Unit & integration tests (Phases 2-4)
├── app.py              # 3-tab Streamlit dashboard (Phase 5)
└── requirements.txt
```

---

## Quickstart

```bash
# 0. Install dependencies
pip install -r requirements.txt

# 1. Build dataset (omit --synthetic once real IEX CSV/Excel files are in data/raw/)
python -m src.features.build_dataset --days 90 --synthetic

# 2. Train baseline, run benchmark, and generate trader signals
python -m src.models.baseline_lgbm
python -m src.models.benchmark
python -m src.agent.trader_agent

# 3. Verify pipeline & launch dashboard
python -m pytest -v
streamlit run app.py
```

### Optional Colab T4 Foundation Model Drop-In
1. Upload `data/processed/features_hourly.parquet` and `data/processed/split_manifest.json` to `notebooks/timesfm_eval.ipynb` and `notebooks/kronos_eval.ipynb` in Google Colab (T4 GPU).
2. Download `preds_timesfm.parquet` and `preds_kronos.parquet` into `data/processed/`.
3. Re-run `python -m src.models.benchmark` and `python -m src.agent.trader_agent` to update the leaderboard, ensemble, trader brief, and dashboard.
