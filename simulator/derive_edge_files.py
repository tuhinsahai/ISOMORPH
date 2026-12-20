"""edge_list, edge_utilisation.npy and edge_saturation.npy of a rollout.

Usage:
    python simulator/derive_edge_files.py --scenario_dir DIR [--out_dir DIR] [--tau 0.9]
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd

STATIC_UPSTREAM_EDGES = [
    ("SanFrancisco", "Nashville", 4, 5000.0, 3), ("StLouis", "Nashville", 2, 5000.0, 3),
    ("Orlando", "Nashville", 2, 5000.0, 3), ("Nashville", "Atlanta", 1, 15000.0, 3),
    ("Atlanta", "Chicago", 8, 4000.0, 3), ("Atlanta", "Charlotte", 7, 4000.0, 3),
    ("Atlanta", "Memphis", 7, 4000.0, 3), ("Chicago", "Columbus", 2, 4000.0, 3),
    ("Charlotte", "Richmond", 2, 4000.0, 3), ("Columbus", "Philadelphia", 2, 4000.0, 3),
    ("Richmond", "Philadelphia", 1, 4000.0, 3), ("Richmond", "Baltimore", 3, 3000.0, 3),
    ("Columbus", "Baltimore", 3, 3000.0, 3), ("Memphis", "Baltimore", 2, 3000.0, 3),
]
LAST_MILE_EDGES = [("Philadelphia", "NewYork", 1), ("Baltimore", "NewYork", 2)]
ITEM_AVG_VOL, TARGET_RATIO, PACKING_EFF, PHIL_SHARE, BALT_SHARE = 2.5, 1.20, 0.93, 0.55, 0.45


def item_volumes(n_items: int = 50) -> dict[str, float]:
    random.seed(2025)
    return {f"I{i:02d}": round(random.uniform(1.0, 4.0), 2) for i in range(1, n_items + 1)}


def run_demand_tensor(scenario_dir: Path, scenario: dict, n_items: int, horizon: str) -> tuple[np.ndarray, int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from Supplychaingeo_item50 import build_demand_fn
    released = np.load(scenario_dir / "demand_signals.npy")
    ids = [f"I{i:02d}" for i in range(1, n_items + 1)]
    seed = int(scenario.get("seed", 2025))
    rng = (float(scenario.get("base_lambda_lo", 80)), float(scenario.get("base_lambda_hi", 250)))
    horizons = [52560, 7300] if horizon == "auto" else [int(horizon)]
    for T in horizons:
        _, lam = build_demand_fn(ids, T, seed, base_lambda_range=rng, scenario=scenario)
        if np.array_equal(lam[: released.shape[0]], released):
            return lam, T
    sys.exit(f"demand tensor at horizons {horizons} does not match {scenario_dir}/demand_signals.npy")


def back_solve_last_mile_cv(n_items: int, lam: np.ndarray) -> tuple[float, float]:
    raw = n_items * float(lam.mean()) * ITEM_AVG_VOL * TARGET_RATIO / PACKING_EFF
    return float(round(raw * PHIL_SHARE / 3 / 100) * 100), float(round(raw * BALT_SHARE / 3 / 100) * 100)


def build_edge_df(scenario_dir: Path, scenario: dict, n_items: int = 50, horizon: str = "auto") -> pd.DataFrame:
    cs = float(scenario.get("containers_scale", 1.0))
    lam, T = run_demand_tensor(scenario_dir, scenario, n_items, horizon)
    phil_cv, balt_cv = back_solve_last_mile_cv(n_items, lam)
    print(f"  demand tensor at horizon {T} (mean {lam.mean():.1f}) -> last-mile container volumes {phil_cv:.0f} / {balt_cv:.0f}")
    rows, eid = [], 0
    for frm, to, tt, cv, nc in STATIC_UPSTREAM_EDGES + [(f, t, tt, cv, 3) for (f, t, tt), cv in zip(LAST_MILE_EDGES, [phil_cv, balt_cv])]:
        nc_s = max(1, int(round(nc * cs)))
        rows.append({"edge_id": eid, "from": frm, "to": to, "travel_time_days": tt,
                     "container_volume": cv, "num_containers": nc_s, "cap_per_day": cv * nc_s})
        eid += 1
    return pd.DataFrame(rows)


def read_shipments(scenario_dir: Path) -> pd.DataFrame:
    cols = ["day", "item", "units", "path_nodes"]
    p = scenario_dir / "shipments.parquet"
    if p.exists():
        return pd.read_parquet(p, columns=cols)
    return pd.read_csv(scenario_dir / "shipments.csv", usecols=cols)


def compute_utilization(sh: pd.DataFrame, edge_df: pd.DataFrame, vols: dict, n_days: int) -> np.ndarray:
    e2i = {(r["from"], r["to"]): int(r["edge_id"]) for _, r in edge_df.iterrows()}
    vol = np.zeros((n_days, len(edge_df)), dtype=np.float64)
    dropped = 0
    for day, item, units, pn in zip(sh["day"].to_numpy(), sh["item"].to_numpy(), sh["units"].to_numpy(float), sh["path_nodes"].to_numpy()):
        nodes = [s.strip(" '\"") for s in pn.strip("[]").split(",")]
        v = units * vols[item]
        if not 0 <= day < n_days:
            dropped += 1
            continue
        for h in range(len(nodes) - 1):
            vol[day, e2i[(nodes[h], nodes[h + 1])]] += v
    if dropped:
        print(f"  {dropped} shipments outside [0, {n_days}) dropped")
    return vol


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario_dir", required=True, type=Path)
    ap.add_argument("--out_dir", type=Path, default=None, help="default: write next to the rollout files")
    ap.add_argument("--n_days", type=int, default=7300)
    ap.add_argument("--n_items", type=int, default=50)
    ap.add_argument("--tau", type=float, default=0.9, help="saturation threshold")
    ap.add_argument("--demand_horizon", default="auto", help="horizon the run's demand tensor was built over (auto: 52560, then 7300)")
    a = ap.parse_args()
    sdir, out = a.scenario_dir, (a.out_dir or a.scenario_dir)
    if not sdir.is_dir():
        sys.exit(f"scenario_dir not found: {sdir}")
    out.mkdir(parents=True, exist_ok=True)
    sc = json.loads((sdir / "scenario.json").read_text())
    print(f"=== {sdir} (containers_scale={sc.get('containers_scale', 1.0)}) ===")
    edge_df = build_edge_df(sdir, sc, a.n_items, a.demand_horizon)
    vols = item_volumes(a.n_items)
    vol = compute_utilization(read_shipments(sdir), edge_df, vols, a.n_days)
    util = vol / np.maximum(edge_df["cap_per_day"].to_numpy(float), 1e-9)
    if util.max() > 1.0 + 1e-6:
        sys.exit(f"  ERROR: max utilization {util.max():.4f} > 1; capacities do not match the run")
    edge_df.to_parquet(out / "edge_list.parquet", index=False)
    edge_df.to_csv(out / "edge_list.csv", index=False)
    np.save(out / "edge_utilisation.npy", util.astype(np.float32))
    np.save(out / "edge_saturation.npy", (util >= a.tau).astype(np.uint8))
    print(f"  wrote edge_list + edge_utilisation ({util.shape}, mean {util.mean():.3f}, max {util.max():.3f}) + edge_saturation (frac {float((util >= a.tau).mean()):.4f})")


if __name__ == "__main__":
    main()
