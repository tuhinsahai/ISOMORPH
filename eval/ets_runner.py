"""Holt-Winters exponential smoothing baseline.
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np

try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False

from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _fit_and_forecast_one(
    ctx: np.ndarray, H: int,
    trend: str | None,
    seasonal: str | None,
    seasonal_periods: int,
    damped_trend: bool,
) -> np.ndarray:
    ctx = np.asarray(ctx, dtype=np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                ctx,
                trend=trend, seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                damped_trend=damped_trend,
                initialization_method="estimated",
            )
            res = model.fit()
            fc = np.asarray(res.forecast(steps=H), dtype=np.float32)
            if not np.isfinite(fc).all():
                raise ValueError("non-finite forecast")
            return fc
    except Exception:
        return np.full(H, float(ctx[-1]), dtype=np.float32)


def predict_rolling_origin(
    D: np.ndarray,
    window_starts: list[int],
    L: int = 512, H: int = 30,
    trend: str | None = "add",
    seasonal: str | None = "add",
    seasonal_periods: int = 7,
    damped_trend: bool = False,
    n_jobs: int = -1,
) -> np.ndarray:
    n_windows = len(window_starts)
    n_items = D.shape[1]
    y_pred = np.zeros((n_windows, H, n_items), dtype=np.float32)

    tasks = []
    for wi, t in enumerate(window_starts):
        ctx_all = D[t - L:t, :]
        for j in range(n_items):
            tasks.append((wi, j, ctx_all[:, j]))

    total = len(tasks)
    t0 = time.time()

    if _HAS_JOBLIB and n_jobs != 1:
        print(f"  running {total} ETS fits with joblib n_jobs={n_jobs}",
              file=sys.stderr)
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
            delayed(_fit_and_forecast_one)(
                ctx, H, trend, seasonal, seasonal_periods, damped_trend)
            for (_, _, ctx) in tasks
        )
        for (wi, j, _), fc in zip(tasks, results):
            y_pred[wi, :, j] = fc
    else:
        print(f"  running {total} ETS fits sequentially "
              f"(joblib={'off' if _HAS_JOBLIB else 'missing'})",
              file=sys.stderr)
        for idx, (wi, j, ctx) in enumerate(tasks):
            y_pred[wi, :, j] = _fit_and_forecast_one(
                ctx, H, trend, seasonal, seasonal_periods, damped_trend)
            if (idx + 1) % 200 == 0 or idx + 1 == total:
                el = time.time() - t0
                rate = (idx + 1) / max(el, 1e-9)
                eta = (total - idx - 1) / max(rate, 1e-9)
                print(f"    {idx+1:5d}/{total}  "
                      f"elapsed={el/60:5.1f}min  eta={eta/60:5.1f}min",
                      file=sys.stderr)

    dt = time.time() - t0
    print(f"  ETS done: {total} fits in {dt/60:.1f} min "
          f"({dt/total:.2f} s/fit avg)", file=sys.stderr)
    return y_pred


def collect_y_true(D: np.ndarray, window_starts: list[int],
                   H: int) -> np.ndarray:
    n_windows = len(window_starts)
    n_items = D.shape[1]
    y_true = np.zeros((n_windows, H, n_items), dtype=np.float32)
    for wi, t in enumerate(window_starts):
        y_true[wi] = D[t:t + H]
    return y_true
