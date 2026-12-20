"""Forecast metrics at horizons h in {1, 7, 14, 30}.
"""
from __future__ import annotations

import numpy as np


HORIZONS = [1, 7, 14, 30]


def _smape_term(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    num = 2.0 * np.abs(y_true - y_pred)
    den = np.abs(y_true) + np.abs(y_pred)
    out = np.where(den > 0, num / den, 0.0)
    return 100.0 * out


def metrics_at_horizons(
    y_true: np.ndarray, y_pred: np.ndarray, mase_denom: np.ndarray,
    horizons: list[int] = HORIZONS,
) -> dict:
    n_windows, H, n_items = y_true.shape
    out = {}
    abs_err = np.abs(y_true - y_pred)
    sq_err  = (y_true - y_pred) ** 2
    smape   = _smape_term(y_true, y_pred)

    for h in horizons:
        if h > H:
            continue
        mae   = abs_err[:, :h, :].mean(axis=(0, 1))
        rmse  = np.sqrt(sq_err[:, :h, :].mean(axis=(0, 1)))
        smap  = smape[:, :h, :].mean(axis=(0, 1))
        mase  = mae / mase_denom

        out[("MAE", h)]   = mae
        out[("RMSE", h)]  = rmse
        out[("SMAPE", h)] = smap
        out[("MASE", h)]  = mase
    return out


def to_long_dataframe(metric_dict: dict, item_ids: list[str],
                      model: str, dataset: str):
    import pandas as pd
    rows = []
    for (metric, h), arr in metric_dict.items():
        for i, iid in enumerate(item_ids):
            rows.append({
                "model": model, "dataset": dataset,
                "channel": iid, "metric": metric, "h": h,
                "value": float(arr[i]),
            })
    return pd.DataFrame(rows)
