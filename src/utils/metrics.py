"""Forecast evaluation metrics for IEX Market Clearing Price (Rs/MWh)."""

from __future__ import annotations

import numpy as np


def compute_forecast_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and sMAPE (%) on non-null pairs."""
    actual = np.asarray(y_true, dtype="float64")
    pred = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(actual) & np.isfinite(pred)
    actual = actual[mask]
    pred = pred[mask]

    if actual.size == 0:
        raise ValueError("No finite actual/predicted pairs provided for metric evaluation.")

    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    nonzero = np.abs(actual) > 1e-6
    mape = float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100.0) if nonzero.any() else float("nan")

    denom = np.abs(actual) + np.abs(pred)
    valid_smape = denom > 1e-6
    smape = (
        float(np.mean(2.0 * np.abs(err[valid_smape]) / denom[valid_smape]) * 100.0)
        if valid_smape.any()
        else float("nan")
    )

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "smape_pct": round(smape, 2),
    }
