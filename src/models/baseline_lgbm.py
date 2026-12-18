"""Local LightGBM baseline forecaster for IEX DAM Market Clearing Price (Rs/MWh)."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.splits import get_chronological_splits, save_predictions
from src.utils.config import FEATURES_HOURLY_PARQUET, PROCESSED_DATA_DIR
from src.utils.metrics import compute_forecast_metrics

LGBM_PREDS_PARQUET = PROCESSED_DATA_DIR / "preds_lgbm.parquet"
NAIVE_24H_PREDS_PARQUET = PROCESSED_DATA_DIR / "preds_naive_24h.parquet"
LGBM_IMPORTANCE_CSV = PROCESSED_DATA_DIR / "lgbm_feature_importance.csv"
LGBM_MODEL_TXT = PROCESSED_DATA_DIR / "lgbm_model.txt"

# Columns that must NEVER enter X because they are identifiers, targets,
# non-numeric strings, or same-hour realizations not known 24h in advance.
LEAKAGE_AND_NON_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "timestamp",
        "mcp",
        "mcp_open",
        "mcp_high",
        "mcp_low",
        "mcp_close",
        "block_count",
        "mcv_mw",
        "purchase_bid_mw",
        "sell_bid_mw",
        "is_synthetic",
        "headline_summary",
    }
)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return strictly causal numeric feature columns safe for Day-Ahead prediction."""
    candidates: list[str] = []
    for col in df.columns:
        if col in LEAKAGE_AND_NON_FEATURE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            candidates.append(col)
    if not candidates:
        raise ValueError("No valid numeric feature columns found in dataset.")
    return candidates


def train_and_evaluate_lgbm(
    features_path: Path = FEATURES_HOURLY_PARQUET,
    preds_path: Path = LGBM_PREDS_PARQUET,
    naive_preds_path: Path = NAIVE_24H_PREDS_PARQUET,
    importance_path: Path = LGBM_IMPORTANCE_CSV,
    model_path: Path = LGBM_MODEL_TXT,
    val_hours: int | None = None,
    test_hours: int | None = None,
    random_state: int = 42,
) -> dict:
    """Train LightGBM on chronological splits, evaluate on holdout, and save artifacts."""
    df = pd.read_parquet(features_path)
    splits = get_chronological_splits(df, val_hours=val_hours, test_hours=test_hours)
    feature_cols = select_feature_columns(df)

    train_df = splits.train.dropna(subset=["mcp_lag_24h"]).reset_index(drop=True)
    val_df = splits.val
    test_df = splits.test

    X_train, y_train = train_df[feature_cols], train_df["mcp"]
    X_val, y_val = val_df[feature_cols], val_df["mcp"]
    X_test, y_test = test_df[feature_cols], test_df["mcp"]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )

    fit_kwargs: dict = {
        "eval_metric": "l1",
        "callbacks": [lgb.early_stopping(stopping_rounds=75, verbose=False)],
    }
    try:
        model.fit(X_train, y_train, eval_X=X_val, eval_y=y_val, **fit_kwargs)
    except TypeError:
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], **fit_kwargs)

    val_pred = np.clip(model.predict(X_val), 0.0, 10000.0)
    test_pred = np.clip(model.predict(X_test), 0.0, 10000.0)

    val_metrics = compute_forecast_metrics(y_val.to_numpy(), val_pred)
    test_metrics = compute_forecast_metrics(y_test.to_numpy(), test_pred)

    preds_df = save_predictions(
        pd.DataFrame(
            {
                "timestamp": test_df["timestamp"],
                "y_true": y_test.to_numpy(),
                "y_pred": test_pred,
            }
        ),
        preds_path,
    )

    if "mcp_lag_24h" in test_df.columns and test_df["mcp_lag_24h"].notna().all():
        save_predictions(
            pd.DataFrame(
                {
                    "timestamp": test_df["timestamp"],
                    "y_true": y_test.to_numpy(),
                    "y_pred": test_df["mcp_lag_24h"].to_numpy(),
                }
            ),
            naive_preds_path,
        )

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_gain": model.booster_.feature_importance(importance_type="gain"),
                "importance_split": model.booster_.feature_importance(importance_type="split"),
            }
        )
        .sort_values("importance_gain", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(importance_path, index=False)
    model.booster_.save_model(str(model_path))

    return {
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "n_features": len(feature_cols),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(preds_df),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "top_features": importance_df.head(10).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate local LightGBM baseline.")
    parser.add_argument("--features-path", type=Path, default=FEATURES_HOURLY_PARQUET)
    parser.add_argument("--val-hours", type=int, default=None)
    parser.add_argument("--test-hours", type=int, default=None)
    args = parser.parse_args()

    result = train_and_evaluate_lgbm(
        features_path=args.features_path,
        val_hours=args.val_hours,
        test_hours=args.test_hours,
    )
    print(
        f"LightGBM trained (best_iter={result['best_iteration']}, "
        f"features={result['n_features']}, test_rows={result['test_rows']})"
    )
    print(f"Validation metrics: {result['val_metrics']}")
    print(f"Test metrics:       {result['test_metrics']}")
    print("Top 5 features by gain:")
    for row in result["top_features"][:5]:
        print(f"  - {row['feature']}: gain={row['importance_gain']:.1f} (splits={row['importance_split']})")


if __name__ == "__main__":
    main()

