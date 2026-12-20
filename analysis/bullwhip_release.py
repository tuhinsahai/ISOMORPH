"""Bullwhip ratios (variance of inflow over variance of outflow) per node and tier.

Usage:
    python analysis/bullwhip_release.py [--roots DIR [DIR ...]] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_REPO = Path(__file__).resolve().parents[1]

TIER = {
    "NewYork": "Destination",
    "Baltimore": "Tier-5", "Philadelphia": "Tier-5",
    "Columbus": "Tier-4", "Richmond": "Tier-4",
    "Charlotte": "Tier-3", "Chicago": "Tier-3", "Memphis": "Tier-3",
    "Atlanta": "Tier-2",
    "Nashville": "Hub",
}
ORDER = ["Destination", "Tier-5", "Tier-4", "Tier-3", "Tier-2", "Hub"]
BURN = 365
MIN_ITEMS = 25


def default_roots() -> list[Path]:
    mix = _REPO / "data" / "output_mixture"
    extensions = {"disruption_mid", "reservoir_tight", "warehouse_cap2x", "tt_noise10"}
    roots = []
    for p in sorted(q for q in mix.iterdir() if q.is_dir()):
        if p.name in extensions:
            continue
        roots.append(p / "seed2025" if (p / "seed2025").is_dir() else p)
    return roots


def rollout_name(d: Path) -> str:
    sj = d / "scenario.json"
    if sj.exists():
        try:
            name = json.loads(sj.read_text()).get("name")
            if name:
                return str(name)
        except (OSError, ValueError):
            pass
    return d.name


def read(d: Path, name: str, cols: list[str]) -> pd.DataFrame:
    p = d / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p, columns=cols)
    return pd.read_csv(d / f"{name}.csv", usecols=cols)


def bins(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x
    n = (len(x) // w) * w
    return x[:n].reshape(-1, w).sum(axis=1)


def one_rollout(d: Path) -> pd.DataFrame:
    dr = read(d, "daily_records", ["day", "item", "demand"])
    sh = read(d, "shipments", ["day", "arrival_day", "from", "to", "item", "units"])
    T = int(dr["day"].max()) + 1
    items = sorted(dr["item"].unique())

    out = (sh.groupby(["from", "item", "day"])["units"].sum().reset_index()
             .rename(columns={"from": "node", "day": "t"}))
    inn = (sh.groupby(["to", "item", "arrival_day"])["units"].sum().reset_index()
             .rename(columns={"to": "node", "arrival_day": "t"}))

    def dense(df: pd.DataFrame) -> dict:
        res: dict = {}
        for (n, i), g in df.groupby(["node", "item"]):
            v = np.zeros(T)
            idx = g["t"].to_numpy(int)
            m = idx < T
            v[idx[m]] = g["units"].to_numpy()[m]
            res.setdefault(n, {})[i] = v
        return res

    outflow, inflow = dense(out), dense(inn)

    outflow.setdefault("NewYork", {})
    for i, g in dr.groupby("item"):
        v = np.zeros(T)
        v[g["day"].to_numpy(int)] = g["demand"].to_numpy()
        outflow["NewYork"][i] = v

    rows = []
    for w in (1, 30):
        for node, tier in TIER.items():
            for i in items:
                dd = outflow.get(node, {}).get(i)
                oo = inflow.get(node, {}).get(i)
                if dd is None or oo is None:
                    continue
                a, b = bins(dd[BURN:], w), bins(oo[BURN:], w)
                if len(a) < 2:
                    continue
                vd, vo = a.var(ddof=1), b.var(ddof=1)
                if vd == 0 or vo == 0:
                    continue
                rows.append(dict(window=w, node=node, tier=tier, item=i, B=vo / vd))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="*", type=Path, default=None,
                    help="rollout directories (default: the released cohort)")
    ap.add_argument("--out", type=Path, default=_REPO / "results" / "bullwhip_release",
                    help="output directory")
    args = ap.parse_args()
    roots = args.roots or default_roots()
    args.out.mkdir(parents=True, exist_ok=True)

    parts = []
    for d in roots:
        df = one_rollout(d)
        df["rollout"] = rollout_name(d)
        parts.append(df)
        print(f"ok {df['rollout'].iloc[0]:22s} pairs={len(df) // 2}", flush=True)
    raw = pd.concat(parts, ignore_index=True)
    raw.to_csv(args.out / "bullwhip_release_raw.csv", index=False)
    print(f"rollouts: {raw['rollout'].nunique()}")

    node_tabs, tier_tabs = {}, {}
    for w, lab in [(1, "daily"), (30, "monthly")]:
        s = raw[raw["window"] == w]
        nd = s.groupby(["rollout", "node"])["B"].agg(["mean", "count"]).reset_index()
        nd = nd[nd["count"] >= MIN_ITEMS]
        nd["tier"] = nd["node"].map(TIER)
        node_tabs[lab] = nd.groupby("node")["mean"].mean()
        t = nd.groupby(["rollout", "tier"])["mean"].mean().unstack()[ORDER]
        n = t.notna().sum()
        tier_tabs[lab] = pd.DataFrame({
            "mean": t.mean(),
            "ci95": t.std(ddof=1) / np.sqrt(n) * stats.t.ppf(0.975, n - 1),
            "n_rollouts": n,
        })
    tier_tabs["daily"]["mean"] = node_tabs["daily"].groupby(pd.Series(TIER)).mean().reindex(ORDER)
    tier_tabs["daily"]["ci95"] = np.nan

    per_node = pd.DataFrame({"tier": pd.Series(TIER),
                             "daily": node_tabs["daily"],
                             "monthly": node_tabs["monthly"]}).loc[list(TIER)]
    per_tier = pd.concat({"daily": tier_tabs["daily"],
                          "monthly": tier_tabs["monthly"]}, axis=1).loc[ORDER]
    per_node.to_csv(args.out / "bullwhip_release_per_node.csv")
    per_tier.to_csv(args.out / "bullwhip_release_per_tier.csv")
    print("\nper-tier:\n", per_tier.round(3).to_string())
    print("\nper-node:\n", per_node.round(2).to_string())

    nodes_of = {t: ", ".join(n for n, tt in TIER.items() if tt == t) for t in ORDER}
    with open(args.out / "tab_bullwhip_validation_rows.tex", "w") as f:
        for t in ORDER:
            r = per_tier.loc[t]
            f.write(f"{t:12s} & {nodes_of[t]:34s} & ${r[('daily', 'mean')]:.2f}$ & "
                    f"${r[('monthly', 'mean')]:.2f} \\pm {r[('monthly', 'ci95')]:.2f}$ \\\\\n")
    with open(args.out / "tab_bullwhip_pernode_rows.tex", "w") as f:
        for n, r in per_node.iterrows():
            f.write(f"{n:13s} & {r['tier']:11s} & ${r['daily']:.2f}$ & ${r['monthly']:.2f}$ \\\\\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
