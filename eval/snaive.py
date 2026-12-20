"""Seasonal-naive baseline.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def seasonal_denom(D_train: np.ndarray, m: int) -> np.ndarray:
    if D_train.shape[0] <= m:
        return np.ones(D_train.shape[1], dtype=np.float32)
    diff = np.abs(D_train[m:] - D_train[:-m])
    den = diff.mean(axis=0).astype(np.float32)
    return np.where(den > 0, den, 1.0)


def seasonal_naive_mae(
    D: np.ndarray,
    train_end: int,
    val_end: int,
    L: int,
    H: int,
    stride: int,
    m: int,
    horizons: Sequence[int] = (1, 7, 14, 30),
) -> tuple[np.ndarray, int]:
    T, C = D.shape
    test_start = val_end
    starts = list(range(test_start, T - H + 1, stride))
    starts = [t for t in starts if t - m >= 0]
    n_W = len(starts)
    if n_W == 0:
        return np.zeros((len(horizons), C), dtype=np.float32), 0
    abs_err = np.zeros((n_W, H, C), dtype=np.float32)
    for w, t in enumerate(starts):
        for h in range(H):
            true = D[t + h]
            pred = D[t + h - m]
            abs_err[w, h] = np.abs(true - pred)
    mae_per_h = np.zeros((len(horizons), C), dtype=np.float32)
    for i, h in enumerate(horizons):
        mae_per_h[i] = abs_err[:, :h, :].mean(axis=(0, 1))
    return mae_per_h, n_W
