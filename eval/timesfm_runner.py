"""TimesFM zero-shot rolling-origin inference.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

import timesfm


def load_timesfm(model_id: str = "google/timesfm-2.0-500m-pytorch",
                 context_len: int = 2048, horizon_len: int = 128,
                 per_core_batch_size: int = 32):
    backend = "gpu" if torch.cuda.is_available() else "cpu"
    print(f"  loading {model_id}  on {backend}  "
          f"(L={context_len}, horizon_len={horizon_len}, "
          f"per_core_batch_size={per_core_batch_size})", file=sys.stderr)

    hparams = timesfm.TimesFmHparams(
        backend=backend,
        per_core_batch_size=per_core_batch_size,
        horizon_len=horizon_len,
        num_layers=50,
        use_positional_embedding=False,
        context_len=context_len,
    )
    tfm = timesfm.TimesFm(
        hparams=hparams,
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=model_id),
    )
    return tfm


def predict_rolling_origin(tfm, D: np.ndarray, window_starts: list[int],
                           L: int, H: int,
                           return_quantiles: bool = False):
    n_windows = len(window_starts)
    n_items = D.shape[1]
    y_pred = np.zeros((n_windows, H, n_items), dtype=np.float32)
    y_quantiles = None

    t0 = time.time()
    for wi, t in enumerate(window_starts):
        ctx = D[t - L:t, :]
        inputs = [ctx[:, j].astype(np.float32) for j in range(n_items)]
        freqs = [0] * n_items
        point_fc, quantile_fc = tfm.forecast(inputs=inputs, freq=freqs)
        y_pred[wi] = np.asarray(point_fc[:, :H], dtype=np.float32).T
        if return_quantiles:
            q = np.asarray(quantile_fc[:, :H, 1:], dtype=np.float32)
            if y_quantiles is None:
                y_quantiles = np.zeros((n_windows, H, n_items, q.shape[-1]),
                                       dtype=np.float32)
            y_quantiles[wi] = q.transpose(1, 0, 2)
        if wi == 0 or (wi + 1) % 10 == 0 or wi + 1 == n_windows:
            elapsed = time.time() - t0
            rate = (wi + 1) / max(elapsed, 1e-9)
            eta = (n_windows - wi - 1) / max(rate, 1e-9)
            print(f"  window {wi+1:4d}/{n_windows}  "
                  f"elapsed={elapsed:6.1f}s  "
                  f"rate={rate:5.2f} win/s  "
                  f"eta={eta/60:5.1f}min", file=sys.stderr)
    if return_quantiles:
        return y_pred, y_quantiles
    return y_pred


def collect_y_true(D: np.ndarray, window_starts: list[int],
                   H: int) -> np.ndarray:
    n_windows = len(window_starts)
    n_items = D.shape[1]
    y_true = np.zeros((n_windows, H, n_items), dtype=np.float32)
    for wi, t in enumerate(window_starts):
        y_true[wi] = D[t:t + H]
    return y_true
