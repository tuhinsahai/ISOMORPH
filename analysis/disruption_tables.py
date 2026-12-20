"""Ripple timing and bottleneck share tables for the two edge-cut rollouts.

Usage:
    python analysis/disruption_tables.py [--ripple DIR --bottleneck DIR --out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
TIER = {"Nashville": "Hub", "Atlanta": "Tier-2",
        "Chicago": "Tier-3", "Charlotte": "Tier-3", "Memphis": "Tier-3",
        "Columbus": "Tier-4", "Richmond": "Tier-4",
        "Philadelphia": "Tier-5", "Baltimore": "Tier-5", "NewYork": "Destination"}
ORDER = list(TIER)
PRE_DAYS = 14
SMOOTH = 7
WINDOW = 130
FLOW_THR = (0.30, 0.05)
STOCK_THR = (0.50, 0.10)


def read_table(d: Path, stem: str, cols=None) -> pd.DataFrame:
    p = d / f"{stem}.parquet"
    if p.exists():
        return pd.read_parquet(p, columns=cols)
    return pd.read_csv(d / f"{stem}.csv", usecols=cols)


def load_rollout(d: Path):
    sc = json.loads((d / "scenario.json").read_text())
    t0, ndays = int(sc["disable_from_day"]), int(sc["disable_days"])
    util = np.load(d / "edge_utilisation.npy").astype(np.float64)
    edges = read_table(d, "edge_list")
    inv = read_table(d, "inventory_history", ["day", "node", "item", "on_hand"])
    stock = inv.groupby(["day", "node"])["on_hand"].sum().unstack()
    return sc, t0, ndays, util, edges, stock


def first_day(series: np.ndarray, t0: int, thr: float, window: int):
    seg = series[t0: t0 + window]
    hit = np.where(seg < thr)[0]
    return int(hit[0]) if hit.size else None


def fmt_day(k) -> str:
    return "--" if k is None or (isinstance(k, float) and np.isnan(k)) else f"$t{{+}}{int(k)}$"


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def ripple_rows(d: Path) -> pd.DataFrame:
    sc, t0, ndays, util, edges, stock = load_rollout(d)
    rows = []
    for node in ORDER:
        if node not in stock.columns:
            continue
        s = stock[node].to_numpy(np.float64)
        s_base = s[t0 - PRE_DAYS: t0].mean()
        s_rel = s / max(s_base, 1e-9)
        stock_50 = first_day(s_rel, t0, STOCK_THR[0], WINDOW)
        stock_10 = first_day(s_rel, t0, STOCK_THR[1], WINDOW)
        for _, e in edges[edges["to"] == node].iterrows():
            u = util[:, int(e["edge_id"])]
            u7 = rolling_mean(u, SMOOTH)
            u_base = u7[t0 - PRE_DAYS: t0].mean()
            rows.append({
                "tier": TIER[node], "node": node,
                "edge": f"{e['from']}->{e['to']}",
                "pre_cut_util": u_base,
                "flow_below_30pct": first_day(u7 / max(u_base, 1e-9), t0, FLOW_THR[0], WINDOW),
                "flow_below_0.05": first_day(u7, t0, FLOW_THR[1], WINDOW),
                "pre_cut_stock": s_base,
                "stock_below_50pct": stock_50,
                "stock_below_10pct": stock_10,
            })
    return pd.DataFrame(rows)


def ndays_of(d: Path) -> int:
    return int(json.loads((d / "scenario.json").read_text())["disable_days"])


def bottleneck_rows(d: Path, node: str = "Baltimore") -> pd.DataFrame:
    sc, t0, ndays, util, edges, stock = load_rollout(d)
    inb = edges[edges["to"] == node]
    ids = inb["edge_id"].astype(int).to_numpy()
    names = [f"{f}->{t}" for f, t in zip(inb["from"], inb["to"])]
    cap = inb["cap_per_day"].to_numpy(np.float64)
    half = ndays // 2
    periods = {"pre": (t0 - ndays, t0), "cut1": (t0, t0 + half), "cut2": (t0 + half, t0 + ndays),
               "post": (t0 + ndays, t0 + 2 * ndays)}
    rows = []
    for name_i, (nm, eid) in enumerate(zip(names, ids)):
        r = {"edge": nm}
        for p, (a, b) in periods.items():
            u = util[a:b][:, ids]
            vol = u * cap[None, :]
            active = u.sum(axis=1) > 0
            primary = (u.argmax(axis=1) == name_i) & active
            r[f"{p}_primary_share"] = primary.sum() / max(active.sum(), 1)
            r[f"{p}_volume_share"] = vol[:, name_i].sum() / max(vol.sum(), 1e-9)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ripple", type=Path, default=_REPO / "data/output_mixture/ripple_scenario")
    ap.add_argument("--bottleneck", type=Path, default=_REPO / "data/output_mixture/bottleneck_scenario")
    ap.add_argument("--out", type=Path, default=_REPO / "results/disruption")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rip = ripple_rows(args.ripple)
    rip.to_csv(args.out / "ripple_timing.csv", index=False)
    arrow, eol = "$\\rightarrow$", " \\\\\n"
    with open(args.out / "tab_ripple_rows.tex", "w") as f:
        for _, r in rip.iterrows():
            edge = r["edge"].replace("->", arrow)
            cells = [f"{r['tier']} ({r['node']})", edge,
                     fmt_day(r["flow_below_30pct"]), fmt_day(r["flow_below_0.05"]),
                     fmt_day(r["stock_below_50pct"]), fmt_day(r["stock_below_10pct"])]
            f.write(" & ".join(cells) + eol)
    print("ripple: first day after the cut (window %d d)" % WINDOW)
    print(rip.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    bot = bottleneck_rows(args.bottleneck)
    bot.to_csv(args.out / "bottleneck_shares.csv", index=False)
    with open(args.out / "tab_bottleneck_rows.tex", "w") as f:
        for _, r in bot.iterrows():
            cells = [r["edge"].replace("->", arrow)] + \
                    [f"{100 * r[f'{p}_primary_share']:.0f}" for p in ("pre", "cut2", "post")]
            f.write(" & ".join(cells) + eol)
    print(f"\nbottleneck: Baltimore inbound shares (percent); pre/post = {ndays_of(args.bottleneck)} d, cut1/cut2 = halves of the cut")
    print((bot.set_index("edge") * 100).round(0).astype(int).to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
