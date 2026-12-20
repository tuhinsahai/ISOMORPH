"""Forward-UQ metrics: empirical coverage and weighted CRPS per sample on the K=20 ensemble.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_PRED = _REPO / "results" / "eval" / "network_state_forecast" / \
    "predictions_samples"
_DEFAULT_OUT = _REPO / "results" / "eval" / "forward_uq"

MODELS = {
    "chronos_t5_base":          "Chronos",
    "moirai_1_1_R_base":        "Moirai",
    "timesfm_2_0_500m_pytorch": "TimesFM",
}
TIMESFM_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TARGETS = ["demand", "backlog", "fill_rate", "edge_util"]
HORIZONS = [1, 7, 14, 30]
NOMINAL_PS = [80, 90, 95]

K20_EXTREME = [
    "shock_hi", "shock_xhi",
    "burst_xhi", "burst_extreme",
    "cap_0.3",
    "inv_0.1",
    "lt_20.0",
    "chaos_compound", "chaos_burst",
    "ripple_scenario",
    "bottleneck_scenario",
]
K20_MID = [
    "drift_mid", "drift_hi",
    "burst_mid",
    "cap_0.6", "cap_1.5",
    "inv_0.2", "inv_0.5",
    "lt_5.0", "lt_10.0",
]
K20 = K20_EXTREME + K20_MID

CLIP = {"fill_rate": (0.0, 1.0)}


def load_atoms(fn: Path):
    d = np.load(fn, allow_pickle=True)
    yt = d["y_true"].astype(np.float64)
    if "y_pred_samples" in d.files:
        return d["y_pred_samples"].astype(np.float64), "samples", yt
    if "y_pred_quantiles" in d.files:
        yq = d["y_pred_quantiles"].astype(np.float64)
        return np.moveaxis(yq, -1, 1), "quantiles", yt
    return None


def coverage_maps(atoms: np.ndarray, yt: np.ndarray, kind: str) -> dict:
    out = {}
    if kind == "samples":
        for p in NOMINAL_PS:
            lo = np.percentile(atoms, (100 - p) / 2, axis=1)
            hi = np.percentile(atoms, 100 - (100 - p) / 2, axis=1)
            out[p] = (yt >= lo) & (yt <= hi)
        return out
    levels = {int(round(q * 100)): i for i, q in enumerate(TIMESFM_QUANTILES)}
    for p in NOMINAL_PS:
        lo_lvl, hi_lvl = (100 - p) // 2, 100 - (100 - p) // 2
        if lo_lvl in levels and hi_lvl in levels:
            lo = atoms[:, levels[lo_lvl]]
            hi = atoms[:, levels[hi_lvl]]
            out[p] = (yt >= lo) & (yt <= hi)
    return out


def sample_crps(atoms: np.ndarray, yt: np.ndarray) -> np.ndarray:
    S = atoms.shape[1]
    term1 = np.abs(atoms - yt[:, None]).mean(axis=1)
    srt = np.sort(atoms, axis=1)
    w = (2.0 * np.arange(1, S + 1) - S - 1.0)
    pair_mean = 2.0 * np.tensordot(w, srt, axes=([0], [1])) / (S * S)
    return term1 - 0.5 * pair_mean


def process(fn: Path, target: str):
    loaded = load_atoms(fn)
    if loaded is None:
        return None
    atoms, kind, yt = loaded
    cov = coverage_maps(atoms, yt, kind)
    if target in CLIP:
        lo, hi = CLIP[target]
        atoms = np.clip(atoms, lo, hi)
    crps = sample_crps(atoms, yt)
    return cov, crps, yt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, default=_DEFAULT_PRED,
                    help="directory of <model>_<rollout>_<target>_tensors.npz "
                         "files written with --save_samples")
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    ap.add_argument("--rollouts", nargs="*", default=None,
                    help="override the K=20 ensemble membership")
    ap.add_argument("--clip", choices=["fill_rate", "all", "none"],
                    default="fill_rate",
                    help="which targets' atoms are clipped to their value "
                         "range before CRPS (default: fill rate only)")
    args = ap.parse_args()
    if args.clip == "none":
        CLIP.clear()
    elif args.clip == "all":
        CLIP.update({"demand": (0.0, None), "backlog": (0.0, None),
                     "edge_util": (0.0, 1.0)})
    rollouts = args.rollouts or K20
    args.out.mkdir(parents=True, exist_ok=True)

    cov_rows, crps_rows = [], []
    for target in TARGETS:
        for key, name in MODELS.items():
            n_done = 0
            for r in rollouts:
                fn = args.pred / f"{key}_{r}_{target}_tensors.npz"
                if not fn.exists():
                    continue
                res = process(fn, target)
                if res is None:
                    continue
                cov, crps, yt = res
                n_done += 1
                for h in HORIZONS:
                    if h > crps.shape[1]:
                        continue
                    for p, m in cov.items():
                        cov_rows.append({"model": name, "target": target,
                                         "rollout": r, "h": h, "nominal_p": p,
                                         "coverage": float(m[:, h - 1].mean()),
                                         "n": int(m[:, h - 1].size)})
                    c = crps[:, h - 1]
                    y = yt[:, h - 1]
                    ok = np.isfinite(c) & np.isfinite(y)
                    crps_rows.append({"model": name, "target": target,
                                      "rollout": r, "h": h,
                                      "mean_crps": float(c[ok].mean()),
                                      "sum_crps": float(c[ok].sum()),
                                      "sum_abs_y": float(np.abs(y[ok]).sum()),
                                      "n": int(ok.sum())})
            print(f"[{name} x {target}] {n_done}/{len(rollouts)} rollouts",
                  flush=True)

    cov = pd.DataFrame(cov_rows)
    cov.to_csv(args.out / "coverage_persample.csv", index=False)
    agg = []
    for (m, t, h, p), g in cov.groupby(["model", "target", "h", "nominal_p"]):
        v = g["coverage"].to_numpy()
        n = len(v)
        hw = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)) \
            if n > 1 else float("nan")
        agg.append({"model": m, "target": t, "h": h, "nominal_p": p,
                    "mean_coverage": float(v.mean()), "ci_halfwidth": hw,
                    "n_rollouts": n})
    pd.DataFrame(agg).to_csv(args.out / "coverage_persample_agg.csv", index=False)

    crps = pd.DataFrame(crps_rows)
    crps.to_csv(args.out / "crps_persample.csv", index=False)
    wagg = []
    for (m, t, h), g in crps.groupby(["model", "target", "h"]):
        sc, sy = g["sum_crps"].sum(), g["sum_abs_y"].sum()
        wagg.append({"model": m, "target": t, "h": h,
                     "wcrps": sc / sy if sy > 0 else float("nan"),
                     "sum_crps": sc, "sum_abs_y": sy,
                     "n_rollouts": g["rollout"].nunique()})
    pd.DataFrame(wagg).to_csv(args.out / "crps_persample_wagg.csv", index=False)
    print(f"wrote 4 files to {args.out}")


if __name__ == "__main__":
    main()
