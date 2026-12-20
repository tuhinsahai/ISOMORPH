"""Run the Holt-Winters ETS baseline on one rollout.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import load_dataset, iter_test_windows
from metrics import metrics_at_horizons, to_long_dataframe, HORIZONS
from ets_runner import predict_rolling_origin, collect_y_true


def short_name(model_id: str) -> str:
    return model_id.split("/")[-1].replace("-", "_")


def run(out_dir: Path, model_id: str, results_dir: Path,
        L: int, H: int, stride: int,
        trend: str | None,
        seasonal: str | None,
        seasonal_periods: int,
        damped_trend: bool,
        n_jobs: int,
        max_windows: int | None = None,
        label: str | None = None) -> None:
    print(f"=== {out_dir.name}  with {model_id} "
          f"[trend={trend}, seasonal={seasonal}, m={seasonal_periods}, "
          f"damped={damped_trend}] ===", file=sys.stderr)
    split = load_dataset(out_dir)
    if label is not None:
        split.label = label
    print(f"  T={split.T}  n_items={split.n_items}  "
          f"train_end={split.train_end}  val_end={split.val_end}  "
          f"test=[{split.test_start}, {split.T})", file=sys.stderr)

    starts = list(iter_test_windows(split, L=L, H=H, stride=stride))
    if max_windows is not None:
        starts = starts[:max_windows]
    print(f"  rolling-origin windows: {len(starts)}  "
          f"(L={L}, H={H}, stride={stride})", file=sys.stderr)

    t0 = time.time()
    y_pred = predict_rolling_origin(
        split.D, starts, L=L, H=H,
        trend=trend, seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        damped_trend=damped_trend,
        n_jobs=n_jobs,
    )
    y_true = collect_y_true(split.D, starts, H)
    print(f"  inference done in {(time.time()-t0)/60:.1f} min",
          file=sys.stderr)

    metric_dict = metrics_at_horizons(y_true, y_pred, split.mase_denom,
                                      horizons=HORIZONS)
    long_df = to_long_dataframe(metric_dict, split.item_ids,
                                model=model_id, dataset=split.label)

    sn = short_name(model_id)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_long = results_dir / f"{sn}_{split.label}.csv"
    long_df.to_csv(out_long, index=False)
    print(f"  -> {out_long}", file=sys.stderr)

    out_npz = results_dir / f"{sn}_{split.label}_tensors.npz"
    np.savez_compressed(
        out_npz, y_pred=y_pred, y_true=y_true,
        window_starts=np.asarray(starts, dtype=np.int64),
        item_ids=np.asarray(split.item_ids),
        L=L, H=H, stride=stride, model=model_id, dataset=split.label,
        trend=str(trend), seasonal=str(seasonal),
        seasonal_periods=seasonal_periods,
        damped_trend=int(damped_trend),
    )
    print(f"  -> {out_npz}", file=sys.stderr)

    summary = (long_df
               .groupby(["model", "dataset", "metric", "h"])["value"]
               .agg(mean="mean", median="median",
                    q25=lambda x: x.quantile(0.25),
                    q75=lambda x: x.quantile(0.75),
                    n="count")
               .reset_index())
    out_sum = results_dir / f"{sn}_{split.label}_summary.csv"
    summary.to_csv(out_sum, index=False)
    print(f"  -> {out_sum}", file=sys.stderr)

    print("\n  Headline (median across channels):", file=sys.stderr)
    print(summary.pivot_table(index="metric", columns="h",
                              values="median").to_string(),
          file=sys.stderr)


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(repo / "data"))
    ap.add_argument("--dataset", default="output_mixture/baseline/seed2025")
    ap.add_argument("--scenario_path", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--model_id", default="ets_aaa_7",
                    help="Free-form model id used in filename + CSV column. "
                         "Default 'ets_aaa_7' = ETS(A,A,A) weekly.")
    ap.add_argument("--out", default=str(
        repo / "results" / "eval" / "baseline_and_scenarios"))
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=30)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--trend", default="add",
                    help="ETS trend component: 'add', 'mul', or 'none'.")
    ap.add_argument("--seasonal", default="add",
                    help="ETS seasonal component: 'add', 'mul', or 'none'.")
    ap.add_argument("--seasonal_periods", type=int, default=7)
    ap.add_argument("--damped_trend", action="store_true")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--max_windows", type=int, default=None)
    args = ap.parse_args()

    trend = None if args.trend.lower() in ("none", "") else args.trend
    seasonal = None if args.seasonal.lower() in ("none", "") else args.seasonal

    if args.scenario_path is not None:
        out_dir = Path(args.scenario_path)
    else:
        out_dir = Path(args.root) / args.dataset
    run(out_dir, args.model_id, Path(args.out),
        L=args.L, H=args.H, stride=args.stride,
        trend=trend, seasonal=seasonal,
        seasonal_periods=args.seasonal_periods,
        damped_trend=args.damped_trend,
        n_jobs=args.n_jobs,
        max_windows=args.max_windows,
        label=args.label)


if __name__ == "__main__":
    main()
