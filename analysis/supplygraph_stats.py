"""Per-item statistics for the SupplyGraph comparison.
"""
from __future__ import annotations

import numpy as np

WINDOW = 221

STAGE_PROPS = [
    "cv", "cv_nonzero", "skew",
    "zero_frac", "adi",
    "ac1", "ac7", "weekly_spectral_ratio",
    "cv_w", "skew_w", "ac1_w",
]


def _cv(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 2 or x.mean() <= 0:
        return np.nan
    return float(x.std(ddof=1) / x.mean())


def _skew(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    n, s = len(x), x.std()
    if n < 3 or s <= 0:
        return np.nan
    g1 = ((x - x.mean()) ** 3).mean() / s ** 3
    return float(g1 * np.sqrt(n * (n - 1)) / (n - 2))


def _acf(x: np.ndarray, k: int) -> float:
    x = np.asarray(x, float)
    if len(x) <= k + 2:
        return np.nan
    a, b = x[:-k], x[k:]
    if a.std() <= 0 or b.std() <= 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _weekly_spectral_ratio(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x - x.mean()
    if np.allclose(x, 0):
        return np.nan
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), d=1.0)
    p, f = p[1:], f[1:]
    return float(p[np.argmin(np.abs(f - 1.0 / 7.0))] / p.mean())


def _weekly_sum(x: np.ndarray) -> np.ndarray:
    n = (len(x) // 7) * 7
    return np.asarray(x[:n], float).reshape(-1, 7).sum(axis=1)


def _adi(x: np.ndarray) -> float:
    idx = np.flatnonzero(np.asarray(x) > 0)
    if len(idx) < 2:
        return np.nan
    return float(np.diff(idx).mean())


def per_item_stats(X: np.ndarray) -> dict[str, np.ndarray]:
    X = np.asarray(X, float)
    T, n = X.shape
    out = {k: np.full(n, np.nan) for k in STAGE_PROPS}
    for j in range(n):
        x = X[:, j]
        w = _weekly_sum(x)
        out["cv"][j] = _cv(x)
        out["cv_nonzero"][j] = _cv(x[x > 0])
        out["skew"][j] = _skew(x)
        out["zero_frac"][j] = float((x == 0).mean())
        out["adi"][j] = _adi(x)
        out["ac1"][j] = _acf(x, 1)
        out["ac7"][j] = _acf(x, 7)
        out["weekly_spectral_ratio"][j] = _weekly_spectral_ratio(x)
        out["cv_w"][j] = _cv(w)
        out["skew_w"][j] = _skew(w)
        out["ac1_w"][j] = _acf(w, 1)
    return out


def bullwhip_cv2(up: np.ndarray, down: np.ndarray, agg: int = 1) -> np.ndarray:
    up = np.asarray(up, float)
    down = np.asarray(down, float)
    if agg > 1:
        n = (len(up) // agg) * agg
        up = up[:n].reshape(-1, agg, up.shape[1]).sum(axis=1)
        down = down[:n].reshape(-1, agg, down.shape[1]).sum(axis=1)
    cu = up.std(axis=0) / np.where(up.mean(axis=0) > 0, up.mean(axis=0), np.nan)
    cd = down.std(axis=0) / np.where(down.mean(axis=0) > 0, down.mean(axis=0), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return cu ** 2 / cd ** 2


def lead_lag_days(sales: np.ndarray, other: np.ndarray, max_lag: int = 10) -> int:
    a = np.asarray(sales, float).sum(axis=1)
    b = np.asarray(other, float).sum(axis=1)
    a = a - a.mean()
    b = b - b.mean()
    best, best_lag = -np.inf, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb = a[: len(a) - lag], b[lag:]
        else:
            aa, bb = a[-lag:], b[: len(b) + lag]
        den = np.sqrt((aa * aa).sum() * (bb * bb).sum())
        c = (aa * bb).sum() / den if den > 0 else -np.inf
        if c > best:
            best, best_lag = c, lag
    return int(best_lag)


def summarize(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan"), "n": 0}
    return {
        "median": float(np.median(v)),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
        "n": int(len(v)),
    }
