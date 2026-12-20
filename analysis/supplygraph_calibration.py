"""Number of SupplyGraph properties in band per 221-day window.

Usage:
    python analysis/supplygraph_calibration.py
    python analysis/supplygraph_calibration.py NAME=DIR [NAME=DIR ...] [--detail NAME] [--out FILE.json]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(REPO, "results", "supplygraph_calibration")
LADDER = ["level_I_prime_tuned", "level_II_demand", "level_III_replenishment", "level_IV_calibrated"]
NOT_COHORT = {"disruption_mid", "reservoir_tight", "warehouse_cap2x", "tt_noise10"}
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import supplygraph_stats as stats

WARMUP = 400
W = stats.WINDOW
STAGES = ["sales", "delivery", "factory"]
LAST_MILE, DEST = ["Baltimore", "Philadelphia"], "NewYork"
SOURCES = ["SanFrancisco", "StLouis", "Orlando"]
CROSS = [("B_delivery_over_sales_daily", "delivery", 1), ("B_delivery_over_sales_weekly", "delivery", 7),
         ("B_factory_over_sales_daily", "factory", 1), ("B_factory_over_sales_weekly", "factory", 7)]
LEADLAG = [("leadlag_sales_to_delivery_days", "delivery"), ("leadlag_sales_to_factory_days", "factory")]
KEYS = [f"{s}.{p}" for p in stats.STAGE_PROPS for s in STAGES] + [c[0] for c in CROSS] + [l[0] for l in LEADLAG]


def read_table(d: str, stem: str, cols: list[str]) -> pd.DataFrame:
    p = os.path.join(d, stem + ".parquet")
    if os.path.exists(p):
        return pd.read_parquet(p, columns=cols)
    return pd.read_csv(os.path.join(d, stem + ".csv"), usecols=cols)


def stage_matrices(d: str):
    dd = read_table(d, "daily_records", ["day", "item", "demand"])
    ds = read_table(d, "shipments", ["day", "from", "to", "item", "units"])
    T = int(dd["day"].max()) + 1
    items = sorted(dd["item"].unique())

    def mat(df, col):
        m = df.pivot_table(index="day", columns="item", values=col, aggfunc="sum")
        return m.reindex(index=range(T), columns=items, fill_value=0).fillna(0).to_numpy(float)

    return {"sales": mat(dd, "demand"),
            "delivery": mat(ds[ds["from"].isin(LAST_MILE) & (ds["to"] == DEST)], "units"),
            "factory": mat(ds[ds["from"].isin(SOURCES)], "units")}, T


def _median(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def block_values(m: dict, sl: slice) -> dict:
    sub = {k: v[sl] for k, v in m.items()}
    out = {}
    with np.errstate(all="ignore"):
        for st in STAGES:
            for p, v in stats.per_item_stats(sub[st]).items():
                out[f"{st}.{p}"] = _median(v)
        for name, up, agg in CROSS:
            out[name] = _median(stats.bullwhip_cv2(sub[up], sub["sales"], agg))
        for name, up in LEADLAG:
            out[name] = int(stats.lead_lag_days(sub["sales"], sub[up]))
    return out


def reference(targets: dict, key: str):
    if key.startswith("leadlag"):
        return targets["cross"][key]
    if key.startswith("B_"):
        return targets["cross"][key]
    st, p = key.split(".")
    return targets["stage"][st][p]


def in_band(vals: dict, targets: dict) -> dict:
    hit = {}
    for key in KEYS:
        v, t = vals[key], reference(targets, key)
        if key.startswith("leadlag"):
            hit[key] = int(v == t)
        else:
            hit[key] = int(np.isfinite(v) and t["q25"] <= v <= t["q75"])
    return hit


def default_rollouts() -> list[str]:
    mix = os.path.join(REPO, "data", "output_mixture")
    out = []
    for n in sorted(os.listdir(mix)):
        d = os.path.join(mix, n)
        if not os.path.isdir(d) or n in NOT_COHORT:
            continue
        out.append(f"lib_{n}=" + (os.path.join(d, "seed2025") if os.path.isdir(os.path.join(d, "seed2025")) else d))
    out += [f"{n}=" + os.path.join(REPO, "data", "output_calibration", n, "seed2025") for n in LADDER]
    return out


def main():
    args = [a for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    opt = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    detail, out_path = opt("--detail"), opt("--out")
    if not args:
        args = default_rollouts()
        detail = detail or "level_IV_calibrated"
        os.makedirs(RESULTS, exist_ok=True)
        out_path = out_path or os.path.join(RESULTS, "score_rollouts.json")
    targets = json.load(open(os.path.join(RESULTS, "supplygraph_targets.json")))
    print("SupplyGraph SKUs per stage:", {s: targets["n_skus"][s] for s in STAGES})

    report = {"rollouts": {}}
    print(f"\n{'rollout':24s} {'blocks':>6s}  in band (of {len(KEYS)}): median (min-max) over blocks")
    for a in args:
        name, d = a.split("=", 1)
        m, T = stage_matrices(d)
        nblk = (T - WARMUP) // W
        vals = [block_values(m, slice(WARMUP + b * W, WARMUP + (b + 1) * W)) for b in range(nblk)]
        hits = [in_band(v, targets) for v in vals]
        counts = [sum(h.values()) for h in hits]
        c = sorted(counts)
        report["rollouts"][name] = {
            "dir": os.path.relpath(d, REPO), "days": T, "n_blocks": nblk, "counts": counts,
            "median": c[len(c) // 2], "min": c[0], "max": c[-1], "values": vals,
            "blocks_missed": {k: sum(1 - h[k] for h in hits) for k in KEYS if sum(1 - h[k] for h in hits)}}
        print(f"{name:24s} {nblk:>6d}  {c[len(c) // 2]} ({c[0]}-{c[-1]})", flush=True)

    if detail and detail in report["rollouts"]:
        R = report["rollouts"][detail]
        print(f"\n{detail}: SupplyGraph median [Q25, Q75] / rollout median [min, max] over {R['n_blocks']} blocks")
        n_ok = 0
        for k in KEYS:
            x = np.array([v[k] for v in R["values"]], float)
            med, t = float(np.median(x)), reference(targets, k)
            if k.startswith("leadlag"):
                good, ts = med == t, f"{t}"
            else:
                good, ts = t["q25"] <= med <= t["q75"], f"{t['median']:.2f} [{t['q25']:.2f}, {t['q75']:.2f}]"
            n_ok += good
            print(f"  {k:32s} {ts:>22s} / {med:6.2f} [{x.min():.2f}, {x.max():.2f}]  "
                  f"{'in band' if good else 'out'}  (out in {R['blocks_missed'].get(k, 0)}/{R['n_blocks']} blocks)")
        print(f"  medians in band: {n_ok} of {len(KEYS)}")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(report, f, indent=1)
        print("\nwrote", os.path.relpath(out_path))


if __name__ == "__main__":
    main()
