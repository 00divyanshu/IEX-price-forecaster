"""Phase 5: Interactive Streamlit dashboard for IEX DAM MCP Forecasting & AI Trader Desk."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.models.benchmark import DEFAULT_MODEL_FILES
from src.utils.config import FEATURES_HOURLY_PARQUET, PROCESSED_DATA_DIR

st.set_page_config(
    page_title="IEX DAM Price Forecaster & AI Trader Desk",
    page_icon="⚡",
    layout="wide",
)

ALL_MODEL_FILES: dict[str, str] = {
    **DEFAULT_MODEL_FILES,
    "Ensemble (Inv-MAE)": "preds_ensemble.parquet",
}


@st.cache_data(ttl=60)
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=60)
def load_parquet(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@st.cache_data(ttl=60)
def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=60)
def load_all_model_predictions(processed_dir: Path) -> dict[str, pd.DataFrame]:
    preds: dict[str, pd.DataFrame] = {}
    for name, fname in ALL_MODEL_FILES.items():
        df = load_parquet(processed_dir / fname)
        if df is not None and not df.empty:
            preds[name] = df.sort_values("timestamp").reset_index(drop=True)
    return preds


def _style_signal_table(df: pd.DataFrame):
    def _signal_color(val: str) -> str:
        if val == "BUY":
            return "background-color: #124d2c; color: #b7f5cc; font-weight: 700;"
        if val == "SELL":
            return "background-color: #5c1922; color: #ffc2c9; font-weight: 700;"
        return "background-color: #3a3d45; color: #e2e6ee; font-weight: 600;"

    def _dir_color(val: str) -> str:
        if val == "UP":
            return "color: #ff8a80; font-weight: 600;"
        if val == "DOWN":
            return "color: #69f0ae; font-weight: 600;"
        return "color: #b0bec5;"

    return df.style.map(_signal_color, subset=["signal"]).map(_dir_color, subset=["direction"])


def main() -> None:
    st.title("⚡ IEX Day-Ahead Market (DAM) Forecaster & AI Trader Desk")
    st.caption(
        "Forecasting Indian Energy Exchange Market Clearing Price (MCP in ₹/MWh) across hourly blocks "
        "with LightGBM, foundation models (TimesFM / Kronos), and a grounded AI Trader Agent."
    )

    benchmark_json = load_json(PROCESSED_DATA_DIR / "benchmark_results.json")
    benchmark_csv = load_csv(PROCESSED_DATA_DIR / "benchmark_results.csv")
    importance_csv = load_csv(PROCESSED_DATA_DIR / "lgbm_feature_importance.csv")
    features_df = load_parquet(FEATURES_HOURLY_PARQUET)
    signals_df = load_parquet(PROCESSED_DATA_DIR / "trader_signals.parquet")
    brief_json = load_json(PROCESSED_DATA_DIR / "trader_brief.json")
    manifest_json = load_json(PROCESSED_DATA_DIR / "split_manifest.json")
    model_preds = load_all_model_predictions(PROCESSED_DATA_DIR)

    if benchmark_json is None or not model_preds:
        st.error(
            "Processed model artifacts not found. Run Phase 2–4 commands first:\n"
            "`python -m src.features.build_dataset --days 90 --synthetic`\n"
            "`python -m src.models.baseline_lgbm`\n"
            "`python -m src.models.benchmark`\n"
            "`python -m src.agent.trader_agent`"
        )
        return

    winner_model = str(benchmark_json["winner_model"])
    winner_df = (
        model_preds[winner_model]
        if winner_model in model_preds
        else next(iter(model_preds.values()))
    )

    with st.sidebar:
        st.header("Pipeline Controls")
        if features_df is not None and "is_synthetic" in features_df.columns:
            is_synth = bool(features_df["is_synthetic"].iloc[0])
            if is_synth:
                st.warning("Data Source: Synthetic IEX Sample + Live Open-Meteo Weather")
            else:
                st.success("Data Source: Real IEX DAM Exports + Live Open-Meteo Weather")

        if manifest_json:
            st.markdown(
                f"**Holdout Window:** `{manifest_json['test_start'][:10]}` → `{manifest_json['test_end'][:10]}` "
                f"(`{manifest_json['test_rows']}` hrs)"
            )

        available_models = list(model_preds.keys())
        default_overlay = [m for m in (winner_model, "Naive-24h") if m in available_models]
        selected_models = st.multiselect(
            "Models to plot",
            options=available_models,
            default=default_overlay,
        )
        show_weather_overlay = st.checkbox("Overlay Weighted Temp (°C)", value=True)

        min_date = winner_df["timestamp"].min().date()
        max_date = winner_df["timestamp"].max().date()
        date_range = st.date_input(
            "Filter Holdout Dates",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
    else:
        start_d, end_d = winner_df["timestamp"].min(), winner_df["timestamp"].max()

    tab1, tab2, tab3 = st.tabs(
        ["📈 Market Overview & Forecast", "🏆 Model Benchmark", "🤖 AI Trader Desk"]
    )

    # ------------------------------------------------------------------
    # TAB 1: Market Overview & Forecast
    # ------------------------------------------------------------------
    with tab1:
        win_slice = winner_df[
            (winner_df["timestamp"] >= start_d) & (winner_df["timestamp"] <= end_d)
        ].copy()

        winner_row = (
            benchmark_csv[benchmark_csv["model"] == winner_model].iloc[0]
            if benchmark_csv is not None and not benchmark_csv[benchmark_csv["model"] == winner_model].empty
            else None
        )
        winner_mae = float(winner_row["mae"]) if winner_row is not None else float("nan")
        peak_row = win_slice.loc[win_slice["y_pred"].idxmax()]
        low_row = win_slice.loc[win_slice["y_pred"].idxmin()]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Winning Model", winner_model)
        c2.metric("Test MAE (₹/MWh)", f"₹{winner_mae:,.2f}")
        c3.metric(
            "Peak Predicted MCP",
            f"₹{peak_row['y_pred']:,.0f}/MWh",
            delta=pd.Timestamp(peak_row["timestamp"]).strftime("%d %b %H:%M IST"),
            delta_color="off",
        )
        c4.metric(
            "Lowest Predicted MCP",
            f"₹{low_row['y_pred']:,.0f}/MWh",
            delta=pd.Timestamp(low_row["timestamp"]).strftime("%d %b %H:%M IST"),
            delta_color="off",
        )

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=win_slice["timestamp"],
                y=win_slice["y_true"],
                name="Actual MCP (₹/MWh)",
                line=dict(color="#FFFFFF", width=2.4),
            ),
            secondary_y=False,
        )

        palette = {
            "LightGBM": "#00E5FF",
            "TimesFM": "#FFAB40",
            "Kronos": "#B388FF",
            "Ensemble (Inv-MAE)": "#69F0AE",
            "Naive-24h": "#90A4AE",
        }
        for m_name in selected_models:
            m_df = model_preds[m_name]
            m_slice = m_df[(m_df["timestamp"] >= start_d) & (m_df["timestamp"] <= end_d)]
            fig.add_trace(
                go.Scatter(
                    x=m_slice["timestamp"],
                    y=m_slice["y_pred"],
                    name=f"{m_name} Pred",
                    line=dict(
                        color=palette.get(m_name, "#FFD54F"),
                        width=2.2 if m_name == winner_model else 1.5,
                        dash="dot" if m_name == "Naive-24h" else "solid",
                    ),
                ),
                secondary_y=False,
            )

        if show_weather_overlay and features_df is not None and "temp_weighted" in features_df.columns:
            w_slice = features_df[
                (features_df["timestamp"] >= start_d) & (features_df["timestamp"] <= end_d)
            ]
            fig.add_trace(
                go.Scatter(
                    x=w_slice["timestamp"],
                    y=w_slice["temp_weighted"],
                    name="Weighted Temp (°C)",
                    line=dict(color="rgba(255, 112, 67, 0.55)", width=1.4, dash="dash"),
                ),
                secondary_y=True,
            )

        fig.update_layout(
            height=480,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        fig.update_yaxes(title_text="MCP (₹/MWh)", secondary_y=False)
        fig.update_yaxes(title_text="Weighted Temp (°C)", secondary_y=True, showgrid=False)
        st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: Model Benchmark
    # ------------------------------------------------------------------
    with tab2:
        if benchmark_csv is None or benchmark_csv.empty:
            st.info("Run `python -m src.models.benchmark` to populate benchmark results.")
        else:
            st.subheader("Side-by-Side Model Leaderboard")
            st.dataframe(
                benchmark_csv.style.format(
                    {
                        "mae": "{:,.2f}",
                        "rmse": "{:,.2f}",
                        "mape_pct": "{:.2f}%",
                        "smape_pct": "{:.2f}%",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            col_left, col_right = st.columns(2)
            with col_left:
                melted = benchmark_csv.melt(
                    id_vars="model",
                    value_vars=["mae", "rmse"],
                    var_name="Metric",
                    value_name="Error (₹/MWh)",
                )
                err_fig = px.bar(
                    melted,
                    x="model",
                    y="Error (₹/MWh)",
                    color="Metric",
                    barmode="group",
                    title="MAE vs. RMSE Across Models",
                    text_auto=".1f",
                )
                err_fig.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(err_fig, width="stretch")

            with col_right:
                if importance_csv is not None and not importance_csv.empty:
                    top15 = importance_csv.head(15).sort_values("importance_gain", ascending=True)
                    imp_fig = px.bar(
                        top15,
                        x="importance_gain",
                        y="feature",
                        orientation="h",
                        title="LightGBM Top 15 Features (Gain)",
                    )
                    imp_fig.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10))
                    st.plotly_chart(imp_fig, width="stretch")
                else:
                    st.info("Feature importance CSV not available yet.")

    # ------------------------------------------------------------------
    # TAB 3: AI Trader Desk
    # ------------------------------------------------------------------
    with tab3:
        if signals_df is None or brief_json is None:
            st.info("Run `python -m src.agent.trader_agent` to generate trading signals and brief.")
        else:
            st.subheader(f"Executive Market Brief — {brief_json['focus_date']}")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Market Bias", brief_json["market_bias"])
            b2.metric("Reasoning Engine", brief_json["generation_mode"])
            b3.metric(
                "25th Pct (BUY <=)",
                f"₹{brief_json['thresholds']['p25']:,.0f}",
            )
            b4.metric(
                "75th Pct (SELL >=)",
                f"₹{brief_json['thresholds']['p75']:,.0f}",
            )

            st.info(brief_json["executive_summary"])

            d_col, a_col = st.columns(2)
            with d_col:
                st.markdown("**Key Market Drivers**")
                for item in brief_json.get("key_drivers", []):
                    st.markdown(f"- {item}")
            with a_col:
                st.markdown("**Recommended Desk Actions**")
                for item in brief_json.get("recommended_actions", []):
                    st.markdown(f"- {item}")

            st.divider()
            st.subheader("Hourly Block Signal Schedule")

            sig_slice = signals_df[
                (signals_df["timestamp"] >= start_d) & (signals_df["timestamp"] <= end_d)
            ].copy()

            f1, f2, f3 = st.columns(3)
            sel_signals = f1.multiselect(
                "Signal",
                options=["BUY", "SELL", "WAIT"],
                default=["BUY", "SELL", "WAIT"],
            )
            sel_dirs = f2.multiselect(
                "Direction",
                options=["UP", "DOWN", "FLAT"],
                default=["UP", "DOWN", "FLAT"],
            )
            sel_conf = f3.multiselect(
                "Confidence",
                options=["HIGH", "MEDIUM", "LOW"],
                default=["HIGH", "MEDIUM", "LOW"],
            )

            filtered = sig_slice[
                sig_slice["signal"].isin(sel_signals)
                & sig_slice["direction"].isin(sel_dirs)
                & sig_slice["confidence"].isin(sel_conf)
            ].copy()

            display_cols = [
                c
                for c in (
                    "timestamp",
                    "y_pred",
                    "y_true",
                    "direction",
                    "signal",
                    "confidence",
                    "temp_weighted",
                    "rationale",
                )
                if c in filtered.columns
            ]
            display_df = filtered[display_cols].sort_values("timestamp", ascending=False).reset_index(drop=True)

            st.dataframe(
                _style_signal_table(display_df).format(
                    {
                        "y_pred": "₹{:,.2f}",
                        "y_true": "₹{:,.2f}",
                        "temp_weighted": "{:.1f} °C",
                    },
                    na_rep="-",
                ),
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                label="Download Filtered Signals CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name="iex_trader_signals.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
