"""SupplyGraph reference values (median, Q25, Q75 across SKUs).

Usage:
    python analysis/supplygraph_targets.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supplygraph_stats as stats

SG_UNIT_DIR = os.path.join(
    HERE, "..", "data", "real_world", "Dataset_of_supplyGraph", "Temporal Data", "Unit")
FILES = {
    "sales": "Sales Order.csv",
    "delivery": "Delivery To distributor.csv",
    "factory": "Factory Issue.csv",
    "production": "Production .csv",
}
MIN_NONZERO_DAYS = 60


def load_supplygraph(unit_dir: str = SG_UNIT_DIR):
    frames = {}
    for key, fname in FILES.items():
        df = pd.read_csv(os.path.join(unit_dir, fname), parse_dates=["Date"])
        frames[key] = df.sort_values("Date").reset_index(drop=True)
    skus = [c for c in frames["sales"].columns if c != "Date"]
    mats = {k: f[skus].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
            for k, f in frames.items()}
    keep = {k: (m != 0).sum(axis=0) >= MIN_NONZERO_DAYS for k, m in mats.items()}
    return mats, keep, skus, frames["sales"]["Date"]


def main():
    mats, keep, skus, dates = load_supplygraph()
    T = mats["sales"].shape[0]
    ks = keep["sales"]
    out = {
        "source": f"SupplyGraph Unit streams; per stage, SKUs with >= {MIN_NONZERO_DAYS} non-zero days",
        "n_days": int(T), "n_skus_total": len(skus),
        "n_skus": {k: int(v.sum()) for k, v in keep.items()},
        "skus": {k: [s for s, m in zip(skus, v) if m] for k, v in keep.items()},
        "date_range": [str(dates.min().date()), str(dates.max().date())],
        "stage": {}, "cross": {},
    }
    with np.errstate(all="ignore"):
        for stage in FILES:
            ps = stats.per_item_stats(mats[stage][:, keep[stage]])
            out["stage"][stage] = {k: stats.summarize(v) for k, v in ps.items()}
        for name, up in {"delivery_over_sales": "delivery", "factory_over_sales": "factory"}.items():
            for agg, tag in [(1, "daily"), (7, "weekly"), (30, "monthly")]:
                r = stats.bullwhip_cv2(mats[up][:, ks], mats["sales"][:, ks], agg)
                out["cross"][f"B_{name}_{tag}"] = stats.summarize(r)
            out["cross"][f"leadlag_sales_to_{up}_days"] = stats.lead_lag_days(
                mats["sales"][:, ks], mats[up][:, keep[up]])
    dow = pd.to_datetime(dates).dt.dayofweek.to_numpy()
    S = mats["sales"][:, ks]
    out["sales_weekday_profile_mon_to_sun"] = [float(S[dow == d].mean() / S.mean()) for d in range(7)]
    out["sales_zero_frac_by_weekday_mon_to_sun"] = [float((S[dow == d] == 0).mean()) for d in range(7)]

    out_dir = os.path.join(HERE, "..", "results", "supplygraph_calibration")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.normpath(os.path.join(out_dir, "supplygraph_targets.json"))
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}  (days: {T}, SKUs per stage: {out['n_skus']})")
    print(f"{'stage':10s} {'property':24s} {'median':>8s} {'q25':>8s} {'q75':>8s} {'n':>4s}")
    for stage in ["sales", "delivery", "factory"]:
        for k, s in out["stage"][stage].items():
            print(f"{stage:10s} {k:24s} {s['median']:8.3f} {s['q25']:8.3f} {s['q75']:8.3f} {s['n']:4d}")
    for k, s in out["cross"].items():
        print(k, s if not isinstance(s, dict) else {kk: round(vv, 3) for kk, vv in s.items()})


if __name__ == "__main__":
    main()
