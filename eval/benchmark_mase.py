"""MASE of the zero-shot foundation models on ETTh1, Electricity and Weather.

Usage:
    python eval/benchmark_mase.py [--root data/predictions/benchmarks] [--out results/eval/benchmarks]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATASETS = {"ETTh1": 24, "Electricity": 24, "Weather": 144}
MODELS = {"Chronos": "chronos_t5_base", "Moirai": "moirai_1_1_R_base", "TimesFM": "timesfm_2_0_500m_pytorch"}
HOR = [1, 7, 14, 30]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO / "data" / "predictions" / "benchmarks")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "eval" / "benchmarks")
    a = ap.parse_args()
    rows = []
    for ds, m in DATASETS.items():
        se = np.load(a.root / f"{ds}_seasonal_error.npz")
        seas = se["seasonal_error"].astype(np.float64)
        seas = np.where(seas > 0, seas, np.nan)
        for model, pre in MODELS.items():
            z = np.load(a.root / f"{pre}_{ds}_tensors.npz", allow_pickle=True)
            assert np.array_equal(z["window_starts"], se["window_starts"])
            yp, yt = z["y_pred"].astype(np.float64), z["y_true"].astype(np.float64)
            r = {"dataset": ds, "model": model, "m": m}
            for h in HOR:
                r[f"h{h}"] = float(np.nanmean(np.abs(yp[:, :h, :] - yt[:, :h, :]).mean(axis=1) / seas))
            r["agg"] = float(np.exp(np.mean(np.log([r[f"h{h}"] for h in HOR]))))
            rows.append(r)
    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "benchmark_mase.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
