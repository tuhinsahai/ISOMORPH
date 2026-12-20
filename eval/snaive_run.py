"""Run the seasonal-naive baseline on one rollout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import load_dataset
from snaive import seasonal_naive_mae

HORIZONS = [1, 7, 14, 30]

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_DEFAULT_ROOT = _REPO / "data"
_DEFAULT_OUT = _REPO / "results" / "eval" / "baseline_and_scenarios"


def _make_rows(model_id: str, dataset: str, item_ids: list[str],
               mae_per_h: np.ndarray) -> list[dict]:
    rows = []
    for i, h in enumerate(HORIZONS):
        for j, iid in enumerate(item_ids):
            rows.append({
                "model": model_id, "dataset": dataset,
                "channel": iid, "metric": "MAE", "h": h,
                "value": float(mae_per_h[i, j]),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(_DEFAULT_ROOT))
    ap.add_argument("--dataset", default="output_mixture/baseline/seed2025")
    ap.add_argument("--label", default=None,
                    help="Dataset label written into the CSV. Defaults "
                         "to --dataset's basename.")
    ap.add_argument("--m", type=int, default=7,
                    help="Seasonal lag. 7 is the GluonTS default for "
                         "daily frequency; 1 and 30 are the other lag "
                         "settings used in the multi-lag MASE tables.")
    ap.add_argument("--out", default=str(_DEFAULT_OUT))
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=30)
    ap.add_argument("--stride", type=int, default=30)
    args = ap.parse_args()

    ds_dir = Path(args.root) / args.dataset
    label = args.label or Path(args.dataset).name
    model_id = f"snaive_m{args.m}"

    split = load_dataset(ds_dir)
    T, C = split.D.shape
    print(f"[{model_id}] {label}  T={T}  C={C}  "
          f"train_end={split.train_end}  val_end={split.val_end}")

    mae, n_W = seasonal_naive_mae(
        split.D, split.train_end, split.val_end,
        L=args.L, H=args.H, stride=args.stride, m=args.m,
        horizons=HORIZONS)
    print(f"  windows: {n_W};  MAE @ h={HORIZONS[-1]}"
          f" (mean over channels): {mae[-1].mean():.3f}")

    rows = _make_rows(model_id, label, split.item_ids, mae)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{model_id}_{label}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"  wrote {csv_path}")


if __name__ == "__main__":
    main()
