"""Channel tensor (demand, on-hand, backlog, fill rate, edge utilization) of one rollout.

Usage:
    python eval/mv_build_channels.py --rollout DIR --out FILE.npz [--edge_dir DIR] [--no_edges]
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "simulator"
sys.path.insert(0, str(SIM))

def read(d: Path, name: str, cols=None):
    p = d / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p, columns=cols)
    return pd.read_csv(d / f"{name}.csv", usecols=cols)

def pivot(df, col, items, T):
    return (df.pivot_table(index="day", columns="item", values=col, aggfunc="sum")
              .reindex(index=range(T), columns=items).to_numpy(np.float32))

def edge_util(d: Path, T: int, items: list, params: dict | None):
    import derive_edge_files as dfe
    sh = dfe.read_shipments(d)
    vols = dfe.item_volumes(len(items))
    lam = np.load(d / "demand_signals.npy")
    if params is not None and "lastmile_cap_ratio" in params:
        total_vol = float(lam.mean(axis=0).sum()) * 2.5
        raw = total_vol * float(params["lastmile_cap_ratio"]) / 0.93
        phil, balt = round(raw * 0.55 / 3 / 100) * 100, round(raw * 0.45 / 3 / 100) * 100
    else:
        phil, balt = dfe.back_solve_last_mile_cv(len(items), lam)
    rows = []
    for eid, (frm, to, tt, cv, nc) in enumerate(dfe.STATIC_UPSTREAM_EDGES + [(f, t, tt, cv, 3) for (f, t, tt), cv in zip(dfe.LAST_MILE_EDGES, [phil, balt])]):
        rows.append({"edge_id": eid, "from": frm, "to": to, "travel_time_days": tt, "container_volume": cv,
                     "num_containers": nc, "cap_per_day": cv * nc})
    edge_df = pd.DataFrame(rows)
    vol = dfe.compute_utilization(sh, edge_df, vols, T)
    U = vol / edge_df["cap_per_day"].to_numpy(float)[None, :]
    print(f"  edge utilization: last-mile volumes {phil:.0f}/{balt:.0f}, max U {U.max():.3f}")
    labels = [f"{r['from']}->{r['to']}" for _, r in edge_df.iterrows()]
    return U.astype(np.float32), labels

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rollout", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no_edges", action="store_true")
    ap.add_argument("--edge_dir", type=Path, default=None, help="take edge_utilisation.npy (+edge_list) from this dir instead of deriving")
    a = ap.parse_args()
    d = a.rollout
    dr = read(d, "daily_records", ["day", "item", "demand", "served_from_stock", "dest_on_hand_end_before_ship"])
    items = sorted(dr["item"].unique()); T = int(dr["day"].max()) + 1
    demand = pivot(dr, "demand", items, T)
    served = pivot(dr, "served_from_stock", items, T)
    on_hand = pivot(dr, "dest_on_hand_end_before_ship", items, T)
    with np.errstate(divide="ignore", invalid="ignore"):
        fill = np.where(demand > 0, served / np.maximum(demand, 1e-9), 1.0).astype(np.float32)
    bl = read(d, "backlog_history", ["day", "node", "item", "backlog"]); bl = bl[bl["node"] == "NewYork"]
    backlog = pivot(bl, "backlog", items, T)
    X = np.stack([demand, on_hand, backlog, fill], axis=1)
    out = {"item_ids": np.array(items), "targets": np.array(["demand", "on_hand", "backlog", "fill_rate"]), "X": X}
    if not a.no_edges:
        params = None
        sj = d / "scenario.json"
        if sj.exists():
            s = json.load(open(sj)); params = s.get("params")
        src = a.edge_dir if a.edge_dir is not None else (d if (params is None and (d / "edge_utilisation.npy").exists()) else None)
        if src is not None:
            U = np.load(src / "edge_utilisation.npy").astype(np.float32)[:T]
            try:
                el = read(src, "edge_list"); labels = [f"{r['from']}->{r['to']}" for _, r in el.iterrows()]
            except Exception:
                labels = [f"E{i+1:02d}" for i in range(U.shape[1])]
        else:
            U, labels = edge_util(d, T, items, params)
        out["edge_util"] = U; out["edge_labels"] = np.array(labels)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}: T={T}, items={len(items)}, X{X.shape}" + (f", edge_util{out['edge_util'].shape} max {out['edge_util'].max():.3f}" if 'edge_util' in out else ""))
    for i, t in enumerate(out["targets"]):
        print(f"  {t:9s} mean {X[:, i].mean():9.3f}  zero-frac {(X[:, i]==0).mean():.3f}")

if __name__ == "__main__":
    main()
