"""Moirai forecasts of a channel tensor, separately (uni) or jointly (item3, item4, item4e, item3e, target).

Usage:
    python eval/mv_moirai_run.py --channels FILE.npz --config uni --out FILE.npz --seed 0
"""
from __future__ import annotations
import argparse, sys, time
import numpy as np, pandas as pd, torch
from gluonts.dataset.common import ListDataset
from gluonts.dataset.split import split as gluonts_split
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

def groups_for(config, n_targets, n_items, n_edges):
    G = []
    if config == "uni":
        for t in range(n_targets):
            for i in range(n_items): G.append([(t, i)])
        for j in range(n_edges): G.append([("e", j)])
    elif config in ("item3", "item4", "item4e", "item3e"):
        ts = [0, 1, 2] if config in ("item3", "item3e") else [0, 1, 2, 3]
        for i in range(n_items):
            g = [(t, i) for t in ts]
            if config in ("item4e", "item3e"): g += [("e", j) for j in range(n_edges)]
            G.append(g)
    elif config == "target":
        for t in range(n_targets): G.append([(t, i) for i in range(n_items)])
        if n_edges: G.append([("e", j) for j in range(n_edges)])
    elif config == "all":
        G.append([(t, i) for t in range(n_targets) for i in range(n_items)])
    else:
        raise ValueError(config)
    return G

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--model_id", default="Salesforce/moirai-1.1-R-base")
    ap.add_argument("--L", type=int, default=512); ap.add_argument("--H", type=int, default=30); ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--num_samples", type=int, default=20); ap.add_argument("--batch_size", type=int, default=8); ap.add_argument("--patch_size", default="32")
    ap.add_argument("--max_windows", type=int, default=None); ap.add_argument("--max_groups", type=int, default=None)
    ap.add_argument("--no_edges", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="torch/numpy seed for Moirai sampling")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    Z = np.load(a.channels, allow_pickle=True)
    X = Z["X"].astype(np.float32); T, nT, nI = X.shape
    E = None if (a.no_edges or "edge_util" not in Z.files) else Z["edge_util"].astype(np.float32)
    nE = 0 if E is None else E.shape[1]
    train_end = int(round(T * 0.70)); val_end = int(round(T * 0.85)); test_len = T - val_end
    n_windows = (test_len - a.H) // a.stride + 1
    if a.max_windows: n_windows = min(n_windows, a.max_windows)
    groups = groups_for(a.config, nT, nI, nE)
    if a.max_groups: groups = groups[:a.max_groups]
    sizes = sorted(set(len(g) for g in groups))
    print(f"config={a.config} groups={len(groups)} target_dims={sizes} windows={n_windows} T={T} test_start={val_end}", file=sys.stderr)
    def series(ch):
        return X[:, ch[0], ch[1]] if ch[0] != "e" else E[:, ch[1]]
    start = pd.Period("2000-01-01", freq="D")
    patch = a.patch_size if a.patch_size == "auto" else int(a.patch_size)
    module = MoiraiModule.from_pretrained(a.model_id)
    y_pred = np.full((n_windows, a.H, nT, nI), np.nan, np.float32); y_true = np.full_like(y_pred, np.nan)
    y_pred_e = np.full((n_windows, a.H, nE), np.nan, np.float32) if nE else None; y_true_e = np.full_like(y_pred_e, np.nan) if nE else None
    per_item_edges = nE and a.config in ("item4e", "item3e")
    y_pred_eg = np.full((n_windows, a.H, nI, nE), np.nan, np.float32) if per_item_edges else None
    t0 = time.time(); n = 0
    for k in sizes:
        gidx = [gi for gi, g in enumerate(groups) if len(g) == k]
        entries = []
        for gi in gidx:
            tgt = np.stack([series(c) for c in groups[gi]], axis=0)
            if k == 1: tgt = tgt[0]
            entries.append({"start": start, "target": tgt, "item_id": gi})
        ds = ListDataset(entries, freq="D", one_dim_target=(k == 1))
        _, test_template = gluonts_split(ds, offset=-test_len)
        test_data = test_template.generate_instances(prediction_length=a.H, windows=n_windows, distance=a.stride)
        model = MoiraiForecast(module=module, prediction_length=a.H, context_length=a.L, patch_size=patch,
                               num_samples=a.num_samples, target_dim=k, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        bs = a.batch_size if k <= 50 else 1
        predictor = model.create_predictor(batch_size=bs)
        for fc, lbl in zip(predictor.predict(test_data.input), test_data.label):
            gi = int(lbl["item_id"]); g = groups[gi]
            w = int((lbl["start"] - start).n) - val_end
            assert w % a.stride == 0, (w, a.stride); w //= a.stride
            med = np.median(np.asarray(fc.samples, np.float32), axis=0)
            if med.ndim == 1: med = med[:, None]
            truth = np.asarray(lbl["target"], np.float32)
            if truth.ndim == 1: truth = truth[None, :]
            for ci, ch in enumerate(g):
                if ch[0] == "e":
                    y_pred_e[w, :, ch[1]] = med[:, ci]; y_true_e[w, :, ch[1]] = truth[ci]
                    if per_item_edges: y_pred_eg[w, :, g[0][1], ch[1]] = med[:, ci]
                else: y_pred[w, :, ch[0], ch[1]] = med[:, ci]; y_true[w, :, ch[0], ch[1]] = truth[ci]
            n += 1
            if n % 500 == 0: print(f"  {n}/{len(groups)*n_windows} forecasts, {time.time()-t0:.0f}s", file=sys.stderr)
    out = dict(y_pred=y_pred, y_true=y_true, test_start=val_end, stride=a.stride, H=a.H, L=a.L, config=a.config,
               targets=Z["targets"], item_ids=Z["item_ids"], num_samples=a.num_samples)
    if nE: out.update(y_pred_edge=y_pred_e, y_true_edge=y_true_e, edge_labels=Z["edge_labels"])
    if per_item_edges: out.update(y_pred_edge_by_group=y_pred_eg)
    np.savez_compressed(a.out, **out)
    print(f"done: {n} forecasts in {(time.time()-t0)/60:.1f} min -> {a.out}", file=sys.stderr)

if __name__ == "__main__":
    main()
