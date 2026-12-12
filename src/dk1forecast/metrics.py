"""Forecast accuracy metrics."""

import numpy as np


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    e = y_true - y_pred
    return {
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAE": float(np.mean(np.abs(e))),
        "MAPE": float(np.mean(np.abs(e / y_true)) * 100),
        "R2": float(1 - np.sum(e ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }
