"""MASE at m in {1, 7, 30} from prediction tensors and target series (mase_multi.csv).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_DEFAULT_PRED = _REPO / "results" / "eval" / "network_state_forecast" / \
    "predictions"
_DEFAULT_DATASETS = _REPO / "data" / "network_state_forecast_datasets"
_DEFAULT_OUT = _REPO / "results" / "eval" / "network_state_forecast" / \
    "mase_multi.csv"


MODELS = [
    "chronos_t5_base", "moirai_1_1_R_base", "timesfm_2_0_500m_pytorch",
    "arima_sarima_111_101_7", "ets_aaa_7", "patchtst_base",
]
TARGETS = ["demand", "backlog", "fill_rate", "edge_util"]
HORIZONS = [1, 7, 14, 30]
M_VALUES = [1, 7, 30]
SE_TOL_DEFAULT = {"edge_util": 1e-2}


def load_series(dataset_dir: Path, item_ids: list[str]) -> np.ndarray:
    dr = pd.read_parquet(dataset_dir / "daily_records.parquet",
                         columns=["day", "item", "demand"])
    col = {iid: j for j, iid in enumerate(item_ids)}
    T = int(dr["day"].max() + 1)
    D = np.zeros((T, len(item_ids)), dtype=np.float64)
    D[dr["day"].to_numpy(),
      dr["item"].map(col).to_numpy(dtype=np.int64)] = \
        dr["demand"].to_numpy()
    return D


def seasonal_error(context: np.ndarray, m: int) -> np.ndarray:
    if context.shape[0] <= m:
        return np.zeros(context.shape[1])
    return np.mean(np.abs(context[m:] - context[:-m]), axis=0)


def process_cell(pred_dir: Path, datasets_dir: Path,
                 model_key: str, rollout_stem: str, target: str,
                 se_tol: float = 0.0,
                 ) -> pd.DataFrame | None:
    tensor_fn = pred_dir / f"{model_key}_{rollout_stem}_{target}_tensors.npz"
    if not tensor_fn.exists():
        return None
    dataset_dir = datasets_dir / f"{rollout_stem}_{target}"
    if not dataset_dir.exists():
        return None

    d = np.load(tensor_fn, allow_pickle=True)
    y_pred = d["y_pred"]
    y_true = d["y_true"]
    starts = d["window_starts"]
    L = int(d["L"])
    item_ids = [str(x) for x in d["item_ids"]]
    W, Hmax, C = y_pred.shape

    D = load_series(dataset_dir, item_ids)

    rows = []
    for m in M_VALUES:
        seas = np.zeros((W, C), dtype=np.float64)
        for w, t in enumerate(starts):
            t = int(t)
            ctx = D[max(0, t - L): t]
            seas[w] = seasonal_error(ctx, m)

        for h in HORIZONS:
            if h > Hmax:
                continue
            mae_wc = np.abs(
                y_true[:, :h, :] - y_pred[:, :h, :]).mean(axis=1)
            valid = seas > se_tol
            mase_wc = np.full_like(mae_wc, np.nan, dtype=np.float64)
            mase_wc[valid] = mae_wc[valid] / seas[valid]
            n_valid = int(valid.sum())
            n_masked = int((~valid).sum())
            mase_mean = float(np.nanmean(mase_wc[valid])) \
                if n_valid > 0 else float("nan")
            rows.append({
                "model": model_key,
                "rollout": rollout_stem,
                "target": target,
                "h": h,
                "m": m,
                "mase_mean": mase_mean,
                "mae_mean": float(mae_wc.mean()),
                "n_valid": n_valid,
                "n_masked": n_masked,
            })
    return pd.DataFrame(rows)


def list_rollouts(pred_dir: Path, target: str) -> list[str]:
    stems = set()
    for f in pred_dir.glob(f"*_{target}_summary.csv"):
        name = f.name[:-len(f"_{target}_summary.csv")]
        for m in MODELS:
            if name.startswith(m + "_"):
                stems.add(name[len(m) + 1:])
                break
    return sorted(stems)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", type=Path, default=_DEFAULT_PRED,
                    help="directory holding per-cell prediction tensors "
                         "(<model>_<rollout>_<target>_tensors.npz).")
    ap.add_argument("--datasets", type=Path, default=_DEFAULT_DATASETS,
                    help="directory holding target-recast dataset dirs "
                         "(<rollout>_<target>/daily_records.parquet). "
                         "Produced by extract_target.py.")
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUT,
                    help="output path for mase_multi.csv.")
    ap.add_argument("--se_tol", nargs="*", default=None, metavar="TARGET=TOL",
                    help="per-target seasonal-error tolerance below which a "
                         "(window, channel) cell is masked; default "
                         "edge_util=0.01, other targets 0 (exact-zero rule).")
    args = ap.parse_args()
    se_tol = dict(SE_TOL_DEFAULT)
    if args.se_tol is not None:
        se_tol = {k: float(v) for k, v in (s.split("=") for s in args.se_tol)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for target in TARGETS:
        stems = list_rollouts(args.pred, target)
        print(f"[{target}] {len(stems)} rollouts")
        for model in MODELS:
            for stem in stems:
                df = process_cell(
                    args.pred, args.datasets, model, stem, target,
                    se_tol=se_tol.get(target, 0.0))
                if df is not None:
                    all_rows.append(df)

    if not all_rows:
        print("no cells processed")
        return
    full = pd.concat(all_rows, ignore_index=True)
    full.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(full)} rows)")


if __name__ == "__main__":
    main()
