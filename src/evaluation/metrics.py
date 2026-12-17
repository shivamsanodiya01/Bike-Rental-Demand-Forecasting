"""Regression evaluation metrics for bike rental demand forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    r2_score,
)


def clip_predictions(y_pred: np.ndarray) -> np.ndarray:
    """Clip predicted bike counts to non-negative values."""
    return np.clip(np.asarray(y_pred, dtype=float), 0.0, None)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, R2, and RMSLE on non-negative clipped predictions."""
    y_t = np.clip(np.asarray(y_true, dtype=float), 0.0, None)
    y_p = clip_predictions(y_pred)

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p))
    rmsle = float(np.sqrt(mean_squared_log_error(y_t, y_p)))

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "RMSLE": round(rmsle, 4),
    }
