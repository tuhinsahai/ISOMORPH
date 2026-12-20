"""Runs the ISOMORPH simulator with alternative demand, replenishment and dispatch modules.

Usage:
    python simulator/Supplychaingeo_item50_calibrated.py --config simulator/calibration_configs/level_IV_calibrated.json --write_rollout OUT_DIR
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import os
import sys
import types

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIM_PATH = os.path.normpath(os.path.join(
    HERE, "Supplychaingeo_item50.py"))

DEST = "NewYork"
INTERMEDIATES = ["Nashville", "Atlanta", "Chicago", "Charlotte", "Memphis",
                 "Columbus", "Richmond", "Philadelphia", "Baltimore"]
WINDOW = 221

BOUNDS = {
    "base_lambda_lo": (20.0, 300.0),
    "base_lambda_hi": (40.0, 600.0),
    "nb_k": (0.3, 50.0),
    "profile_jitter": (0.0, 0.5),
    "phi_fast": (0.0, 0.95),
    "sigma_fast": (0.0, 0.6),
    "phi_slow": (0.90, 0.999),
    "sigma_slow": (0.0, 0.6),
    "ema_alpha": (0.01, 1.0),
    "pipeline_mult": (0.5, 14.0),
    "lastmile_cap_ratio": (1.0, 2.0),
    "ss_scale": (0.2, 3.0),
    "leadtime_scale": (0.5, 3.0),
    "bs_target_days": (2.0, 60.0),
    "bs_review_period": (1, 14),
    "bs_min_order_days": (0.0, 10.0),
    "dispatch_kappa": (0.0, 1.0),
    "dispatch_backlog_gain": (0.0, 1.0),
    "dispatch_ma_days": (1, 7),
    "slow_clip": (0.0, 3.0),
    "cp_orders_per_day": (0.3, 30.0),
    "cp_size_cv": (0.1, 2.0),
    "bs_track_gain": (0.0, 1.0),
    "queue_cap_ratio": (0.8, 3.0),
    "queue_cap_alpha": (0.0, 0.3),
    "dest_stock_days": (0.0, 60.0),
    "lag_days": (1, 7),
    "lag_concentration": (0.1, 50.0),
    "common_frac_fast": (0.0, 1.0),
    "common_frac_slow": (0.0, 1.0),
    "phi_lo": (0.5, 0.9999), "phi_hi": (0.5, 0.9999),
    "shock_count_scale": (0.0, 4.0), "shock_height_scale": (0.0, 4.0),
    "seasonal_scale": (0.0, 3.0), "burst_rate_scale": (0.0, 30.0), "burst_height_scale": (0.0, 6.0),
    "containers_scale": (0.3, 3.0),
}
CHOICES = {
    "demand_family": ("nb_weekly", "cp_weekly", "baseline"),
    "replenish_policy": ("sS", "base_stock"),
    "dispatch_rule": ("deficit", "ema_blend", "ma_fulfill", "queue_cap", "random_lag"),
    "bs_signal": ("mean", "ema"),
}

DEFAULT_PARAMS = {
    "demand_family": "nb_weekly",
    "base_lambda_lo": 80.0, "base_lambda_hi": 250.0,
    "nb_k": 1.5,
    "weekday_profile": [1.32, 1.09, 0.99, 1.54, 0.0, 0.26, 1.77],
    "weekday_zero_prob": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "profile_jitter": 0.10,
    "phi_fast": 0.70, "sigma_fast": 0.20,
    "phi_slow": 0.98, "sigma_slow": 0.10,
    "ema_alpha": 0.05, "pipeline_mult": 7.0, "lastmile_cap_ratio": 1.20,
    "ss_scale": 1.0, "leadtime_scale": 1.0,
    "replenish_policy": "sS",
    "bs_nodes": "all",
    "bs_target_days": 10.0, "bs_review_period": 1, "bs_min_order_days": 0.0,
    "dispatch_rule": "deficit", "dispatch_kappa": 0.2, "dispatch_backlog_gain": 0.1,
    "dispatch_ma_days": 2, "slow_clip": 0.0, "bs_signal": "mean", "bs_track_gain": 0.0, "queue_cap_ratio": 1.2, "queue_cap_alpha": 0.03, "dest_stock_days": 0.0, "lag_days": 3, "lag_concentration": 2.0,
    "delivery_skip_prob": [0.0] * 7,
    "phi_lo": 0.9990, "phi_hi": 0.9996, "shock_count_scale": 1.0, "shock_height_scale": 1.0,
    "seasonal_scale": 1.0, "burst_rate_scale": 1.0, "burst_height_scale": 1.0, "containers_scale": 1.0,
    "cp_orders_per_day": 3.0, "cp_size_cv": 0.8,
    "common_frac_fast": 0.0, "common_frac_slow": 0.0,
}


def load_sim_module():
    spec = importlib.util.spec_from_file_location("iso_sim_released", SIM_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_nb_weekly(item_ids, n_steps, seed, p):
    rng = np.random.default_rng(seed)
    n = len(item_ids)
    prof0 = np.asarray(p["weekday_profile"], float)
    prof0 = prof0 / max(prof0.mean(), 1e-9)
    t = np.arange(n_steps)
    dow = t % 7
    lam = np.zeros((n_steps, n), float)
    common = {}
    crng = np.random.default_rng([seed, 7919])
    for name, phi, sig in (("fast", p["phi_fast"], p["sigma_fast"]), ("slow", p["phi_slow"], p["sigma_slow"])):
        r = float(p.get(f"common_frac_{name}", 0.0) or 0.0)
        if r <= 0 or sig <= 0:
            continue
        e = crng.normal(0.0, sig * math.sqrt(max(1 - phi * phi, 1e-9)), n_steps)
        c = np.zeros(n_steps); c[0] = crng.normal(0.0, sig)
        for i in range(1, n_steps):
            c[i] = phi * c[i - 1] + e[i]
        common[name] = (r, c)
    for j in range(n):
        base = rng.uniform(p["base_lambda_lo"], max(p["base_lambda_hi"], p["base_lambda_lo"] + 1e-6))
        jit = np.clip(1.0 + rng.uniform(-p["profile_jitter"], p["profile_jitter"], 7), 0.0, None)
        prof = (prof0 * jit)[dow]
        comps = np.zeros(n_steps)
        clip = float(p.get("slow_clip", 0.0) or 0.0)
        for name, phi, sig in (("fast", p["phi_fast"], p["sigma_fast"]), ("slow", p["phi_slow"], p["sigma_slow"])):
            if sig <= 0:
                continue
            eps = rng.normal(0.0, sig * math.sqrt(max(1 - phi * phi, 1e-9)), n_steps)
            d = np.zeros(n_steps)
            d[0] = rng.normal(0.0, sig)
            for i in range(1, n_steps):
                d[i] = phi * d[i - 1] + eps[i]
            if name in common:
                r, c = common[name]
                d = math.sqrt(1.0 - r) * d + math.sqrt(r) * c
            if name == "slow" and clip > 0:
                d = np.clip(d, -clip, clip)
            comps += d - 0.5 * sig * sig
        lam[:, j] = base * prof * np.exp(comps)
    if p.get("demand_family") == "cp_weekly":
        opd = float(p["cp_orders_per_day"]); cvs = float(p["cp_size_cv"])
        s2 = math.log(1.0 + cvs * cvs); mu_ln = -0.5 * s2
        X = np.zeros((n_steps, n), dtype=int)
        for j in range(n):
            mean_size = lam[:, j].mean() / opd
            N = rng.poisson(np.maximum(lam[:, j] / mean_size, 1e-9))
            tot = np.zeros(n_steps)
            for t in np.nonzero(N)[0]:
                tot[t] = (mean_size * np.exp(rng.normal(mu_ln, math.sqrt(s2), N[t]))).sum()
            X[:, j] = np.rint(tot).astype(int)
    else:
        k = float(p["nb_k"])
        G = rng.gamma(k, 1.0 / k, size=(n_steps, n))
        X = rng.poisson(np.maximum(lam * G, 1e-9)).astype(int)
    pz = np.clip(np.asarray(p.get("weekday_zero_prob", [0.0] * 7), float), 0.0, 1.0)[dow]
    X = np.where(rng.random((n_steps, n)) < pz[:, None], 0, X)

    def demand_fn(day):
        idx = day % n_steps
        return {iid: int(X[idx, j]) for j, iid in enumerate(item_ids)}

    return demand_fn, lam


def make_base_stock_replenish(mod, bs_nodes, target_days, review_period, min_order_days, mean_item_rate,
                              signal="mean", track_gain=0.0):
    allocate = mod.allocate_units_along_path_greedy

    def _replenish(self, day):
        net = self.network
        if not hasattr(self, "bs_pending"):
            self.bs_pending = {nid: {iid: [] for iid in self.items} for nid in bs_nodes}
        if self.round_robin_items and self.item_order:
            k = day % len(self.item_order)
            ids_today = self.item_order[k:] + self.item_order[:k]
        else:
            ids_today = self.item_order[:]
        for nid in bs_nodes:
            node = net.nodes[nid]
            for iid, lst in self.bs_pending[nid].items():
                if not lst:
                    continue
                keep = []
                for arr, q in lst:
                    if arr <= day:
                        node.inventory[iid] = node.inventory.get(iid, 0) + q
                    else:
                        keep.append((arr, q))
                self.bs_pending[nid][iid] = keep

        for nid in self.replenish_order:
            node = net.nodes[nid]
            is_bs = nid in bs_nodes
            if is_bs and (day % review_period) != 0:
                continue
            for iid in ids_today:
                on_hand = node.inventory.get(iid, 0)
                if is_bs:
                    rate = mean_item_rate[iid]
                    g = 1.0 if signal == "ema" else track_gain
                    S_bs = target_days * (rate + g * (self.demand_ema[iid] - rate))
                    pending = sum(q for _, q in self.bs_pending[nid][iid])
                    qty_needed = int(math.floor(S_bs - on_hand - pending))
                    if qty_needed <= 0 or qty_needed < min_order_days * rate:
                        continue
                else:
                    s = node.s_levels.get(iid, 0)
                    if on_hand >= s:
                        continue
                    if node.outstanding_orders.get(iid) is not None:
                        continue
                    S = node.S_levels.get(iid, on_hand)
                    qty_needed = max(S - on_hand, 0)
                    if qty_needed <= 0:
                        continue
                for sup_id, tt, path, pe in self.node_suppliers.get(nid, []):
                    sup_node = net.nodes[sup_id]
                    avail = sup_node.inventory.get(iid, 0)
                    if avail <= 0:
                        continue
                    attempt = min(avail, qty_needed)
                    placed = allocate(self.items[iid], attempt, pe, net.edges)
                    if placed <= 0:
                        continue
                    sup_node.inventory[iid] -= placed
                    arr = day + max(1, int(math.ceil(tt)))
                    if is_bs:
                        self.bs_pending[nid][iid].append((arr, placed))
                    else:
                        node.outstanding_orders[iid] = (arr, placed)
                    row = {"day": day, "arrival_day": arr, "from": sup_id, "to": nid,
                           "item": iid, "units": placed, "path_nodes": path,
                           "edge_times": [net.edges[e].travel_time_days for e in pe]}
                    if self.streaming_out_dir:
                        self._csv_buffers.setdefault('ship', []).append(
                            [day, arr, sup_id, nid, iid, placed, str(path), str(row["edge_times"])])
                    else:
                        self.shipments_log.append(row)
                    break
    return _replenish


_RELEASED_TARGET_LINES = (
    "                pt = self.demand_ema[iid] * self.pipeline_multiplier\n"
    "                ship_target = max(0, int(math.ceil(cb + pt - it - oh)))\n")
_HOOKED_TARGET_LINES = (
    "                ship_target = self._ship_target(iid, cb, it, oh)\n")


def install_dispatch_hook(mod, sim, rule, kappa, gain, ma_days=2, queue_cap=None, queue_cap_alpha=0.0,
                          lag_days=3, lag_conc=2.0, seed=2025, skip_prob=None):
    import inspect, textwrap
    src = inspect.getsource(mod.SupplyChainSimulation.step)
    assert _RELEASED_TARGET_LINES in src, "unexpected SupplyChainSimulation.step() source"
    src = textwrap.dedent(src.replace(_RELEASED_TARGET_LINES, _HOOKED_TARGET_LINES))
    ns = dict(vars(mod))
    _orig_alloc = mod.allocate_units_along_path_greedy
    sim._shipped_acc = {}
    def _alloc_recording(item, max_units, path_edges, network_edges):
        placed = _orig_alloc(item, max_units, path_edges, network_edges)
        sim._shipped_acc[item.item_id] = sim._shipped_acc.get(item.item_id, 0) + placed
        return placed
    ns["allocate_units_along_path_greedy"] = _alloc_recording
    exec(compile(src, "<dispatch_step>", "exec"), ns)
    sim.step = types.MethodType(ns["step"], sim)

    sim._y_hist = []
    _inner = sim.demand_fn
    def _recording_demand_fn(day):
        y = _inner(day)
        sim._y_hist.append(y)
        return y
    sim.demand_fn = _recording_demand_fn

    sim._queue = {}
    sim._queue_day = {}
    sim._cap_level = dict(queue_cap or {})
    sim._sched = {}
    sim._sched_day = {}
    sim._lag_rng = np.random.default_rng(seed + 7919)

    cap_scale = (max(queue_cap.values()) / max(sim.demand_ema[max(queue_cap, key=queue_cap.get)], 1e-9)) if queue_cap else 1.0

    def _ship_target(self, iid, cb, it, oh):
        ema = self.demand_ema[iid]
        deficit = cb + ema * self.pipeline_multiplier - it - oh
        if rule == "deficit":
            return max(0, int(math.ceil(deficit)))
        if rule == "random_lag":
            day = len(self._y_hist) - 1
            if self._sched_day.get(iid) != day:
                self._sched_day[iid] = day
                if day >= 1:
                    y = self._y_hist[day - 1][iid]
                    if y > 0:
                        w = self._lag_rng.dirichlet([lag_conc] * lag_days)
                        sch = self._sched.setdefault(iid, {})
                        for j in range(lag_days):
                            sch[day + j] = sch.get(day + j, 0.0) + y * w[j]
            due = self._sched.get(iid, {}).pop(day, 0.0)
            if skip_prob is not None and self._lag_rng.random() < skip_prob[day % 7]:
                sch = self._sched.setdefault(iid, {})
                sch[day + 1] = sch.get(day + 1, 0.0) + due
                return 0
            return max(0, int(math.ceil(due + gain * cb)))
        if rule == "queue_cap":
            day = len(self._y_hist) - 1
            if self._queue_day.get(iid) != day:
                q = self._queue.get(iid, 0.0) - self._shipped_acc.get(iid, 0)
                self._shipped_acc[iid] = 0
                if day >= 1:
                    q += self._y_hist[day - 1][iid]
                    if queue_cap_alpha > 0:
                        self._cap_level[iid] = ((1 - queue_cap_alpha) * self._cap_level[iid]
                                                + queue_cap_alpha * self._y_hist[day - 1][iid] * cap_scale)
                self._queue[iid] = max(0.0, q)
                self._queue_day[iid] = day
            cap = self._cap_level[iid]
            ship = min(self._queue.get(iid, 0.0) + gain * cb, cap)
            return max(0, int(math.ceil(ship)))
        if rule == "ma_fulfill":
            h = self._y_hist[:-1][-ma_days:]
            if not h:
                return 0
            ma = sum(d[iid] for d in h) / len(h)
            return max(0, int(math.ceil(ma + gain * cb)))
        return max(0, int(math.ceil(kappa * deficit + (1.0 - kappa) * ema + gain * cb)))
    sim._ship_target = types.MethodType(_ship_target, sim)


def run_config(params: dict, warmup: int = 400, window: int = WINDOW, seed: int = 2025,
               verbose: bool = False, write_rollout: str | None = None):
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    mod = load_sim_module()
    T = warmup + window
    scenario = {"name": "calibration", "ss_scale": float(p["ss_scale"]),
                "leadtime_scale": float(p["leadtime_scale"]),
                "base_lambda_lo": float(p["base_lambda_lo"]),
                "base_lambda_hi": float(p["base_lambda_hi"]),
                "phi_lo": float(p.get("phi_lo", 0.9990)), "phi_hi": float(p.get("phi_hi", 0.9996)),
                "shock_count_scale": float(p.get("shock_count_scale", 1.0)),
                "shock_height_scale": float(p.get("shock_height_scale", 1.0)),
                "seasonal_scale": float(p.get("seasonal_scale", 1.0)),
                "burst_rate_scale": float(p.get("burst_rate_scale", 1.0)),
                "burst_height_scale": float(p.get("burst_height_scale", 1.0)),
                "containers_scale": float(p.get("containers_scale", 1.0))}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink if not verbose else sys.stdout):
        sim, net, items, dsig = mod.build_example_simulation_from_adjacency(
            seed=seed, horizon_days=T, pipeline_multiplier=float(p["pipeline_mult"]),
            streaming_out_dir=None, packing="greedy", scenario=scenario,
            demand_horizon=52560 if p["demand_family"] == "baseline" else None)
        item_ids = sorted(items.keys())
        if p["demand_family"] in ("nb_weekly", "cp_weekly"):
            demand_fn, lam = build_nb_weekly(item_ids, T, seed, p)
            sim.demand_fn = demand_fn
        else:
            lam = dsig[:T]
        mean_rate = {iid: float(lam[:, j].mean()) for j, iid in enumerate(item_ids)}
        total_vol = sum(mean_rate[i] for i in item_ids) * 2.5
        raw = total_vol * float(p["lastmile_cap_ratio"]) / 0.93
        net.edges[("Philadelphia", DEST)].container_volume = float(round(raw * 0.55 / 3 / 100) * 100)
        net.edges[("Baltimore", DEST)].container_volume = float(round(raw * 0.45 / 3 / 100) * 100)
        for eid in [("Philadelphia", DEST), ("Baltimore", DEST)]:
            e = net.edges[eid]
            net.weight_cache[eid] = e.travel_time_days / max(e.daily_total_capacity, 1e-9)
        net.compute_paths_to_destination(DEST)
        sim.sorted_warehouses = sorted(
            [(nid, d) for nid, (d, _, _) in net.paths_to_dest.items()
             if nid != DEST and math.isfinite(d)], key=lambda x: x[1])
        sim.ema_alpha = float(p["ema_alpha"])
        sim.demand_ema = {iid: mean_rate[iid] for iid in item_ids}
        dsd = float(p.get("dest_stock_days", 0.0) or 0.0)
        if dsd > 0:
            dest = net.nodes[DEST]
            for iid in item_ids:
                dest.inventory[iid] = int(round(dsd * mean_rate[iid]))
        if p["dispatch_rule"] != "deficit" or float(p["pipeline_mult"]) > 0:
            install_dispatch_hook(mod, sim, p["dispatch_rule"],
                                  float(p["dispatch_kappa"]), float(p["dispatch_backlog_gain"]),
                                  int(p.get("dispatch_ma_days", 2)),
                                  queue_cap={iid: float(p.get("queue_cap_ratio", 1.2)) * mean_rate[iid] for iid in item_ids},
                                  queue_cap_alpha=float(p.get("queue_cap_alpha", 0.0)),
                                  lag_days=int(p.get("lag_days", 3)), lag_conc=float(p.get("lag_concentration", 2.0)),
                                  seed=seed, skip_prob=[float(x) for x in p.get("delivery_skip_prob", [0.0] * 7)])
        if p["replenish_policy"] == "base_stock":
            bs_nodes = INTERMEDIATES if p.get("bs_nodes", "all") == "all" else list(p["bs_nodes"])
            sim._replenish_warehouses = types.MethodType(
                make_base_stock_replenish(mod, bs_nodes, float(p["bs_target_days"]),
                                          int(p["bs_review_period"]), float(p["bs_min_order_days"]),
                                          mean_rate, signal=p.get("bs_signal", "mean"),
                                          track_gain=float(p.get("bs_track_gain", 0.0))), sim)
        dd, ds, svc, di, db, dt = sim.run()
    win = dd[dd["day"] >= T - window]
    fill_rate = float(win["served_from_stock"].sum() / max(win["demand"].sum(), 1))
    if write_rollout:
        write_released_schema(write_rollout, dd, ds, di, db, dt, lam[:T], item_ids, p, seed, T)
    return {"fill_rate": fill_rate}


def write_released_schema(out_dir, dd, ds, di, db, dt, lam, item_ids, params, seed, T):
    import json
    os.makedirs(out_dir, exist_ok=True)
    dd.to_csv(os.path.join(out_dir, "daily_records.csv"), index=False)
    ds2 = ds.copy()
    ds2["path_nodes"] = ds2["path_nodes"].astype(str)
    ds2["edge_times"] = ds2["edge_times"].astype(str)
    ds2.to_csv(os.path.join(out_dir, "shipments.csv"), index=False)
    di.to_csv(os.path.join(out_dir, "inventory_history.csv"), index=False)
    db.to_csv(os.path.join(out_dir, "backlog_history.csv"), index=False)
    dt.to_csv(os.path.join(out_dir, "intransit_history.csv"), index=False)
    svc = dd.groupby("item", as_index=False).agg(total_demand=("demand", "sum"),
                                                 served_from_stock=("served_from_stock", "sum"),
                                                 new_backlog_added=("new_backlog_today", "sum"))
    svc["fill_rate_stock_only"] = (svc["served_from_stock"] / svc["total_demand"]).fillna(0).round(6)
    svc.to_csv(os.path.join(out_dir, "service_summary.csv"), index=False)
    np.save(os.path.join(out_dir, "demand_signals.npy"), np.asarray(lam, float))
    with open(os.path.join(out_dir, "demand_signals_cols.txt"), "w") as f:
        f.write(",".join(item_ids) + "\n")
    with open(os.path.join(out_dir, "scenario.json"), "w") as f:
        json.dump({"name": "supplygraph_calibrated", "seed": seed, "days": T,
                   "generator": "simulator/Supplychaingeo_item50_calibrated.py", "params": params}, f, indent=2)


if __name__ == "__main__":
    import argparse, json, time
    ap = argparse.ArgumentParser(description="Run one configuration and optionally write the rollout.")
    ap.add_argument("--config", required=True, help="JSON file with 'params' (and optionally 'seed', 'days')")
    ap.add_argument("--days", type=int, default=None, help="total simulated days (default: the config's 'days')")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--write_rollout", default=None, help="write the run in the released rollout schema to this dir")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    days = int(a.days or cfg.get("days", 400 + WINDOW))
    seed = int(a.seed if a.seed is not None else cfg.get("seed", 2025))
    t0 = time.time()
    res = run_config(cfg["params"], warmup=days - WINDOW, window=WINDOW, seed=seed, write_rollout=a.write_rollout)
    print(f"{days} days, seed {seed}: run time {time.time()-t0:.1f}s  fill rate (last {WINDOW} d) {res['fill_rate']:.3f}")
    if a.write_rollout:
        print("wrote", a.write_rollout)
