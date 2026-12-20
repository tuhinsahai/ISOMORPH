"""Train (or load) PatchTST on one rollout and run rolling-origin inference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_utils import load_dataset, iter_test_windows
from metrics import metrics_at_horizons, to_long_dataframe, HORIZONS
from patchtst_model import (
    PatchTST, PatchTSTConfig, train_patchtst,
    predict_rolling_origin, collect_y_true,
)


def short_name(model_id: str) -> str:
    return model_id.split("/")[-1].replace("-", "_")


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def run(out_dir: Path, model_id: str, results_dir: Path,
        ckpt_dir: Path,
        cfg: PatchTSTConfig, stride: int,
        epochs: int, batch_size: int, lr: float,
        weight_decay: float, train_stride: int, patience: int,
        device: torch.device, seed: int,
        max_windows: int | None = None,
        force_retrain: bool = False,
        label: str | None = None) -> None:
    print(f"=== {out_dir.name}  with {model_id} "
          f"[L={cfg.L}, H={cfg.H}, patch={cfg.patch_len}/{cfg.stride}, "
          f"d={cfg.d_model}, layers={cfg.n_layers}] ===", file=sys.stderr)
    torch.manual_seed(seed)
    np.random.seed(seed)

    split = load_dataset(out_dir)
    if label is not None:
        split.label = label
    print(f"  T={split.T}  n_items={split.n_items}  "
          f"train_end={split.train_end}  val_end={split.val_end}  "
          f"test=[{split.test_start}, {split.T})", file=sys.stderr)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{short_name(model_id)}_{split.label}.pt"
    meta_path = ckpt_dir / f"{short_name(model_id)}_{split.label}.json"

    model = PatchTST(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params:,}", file=sys.stderr)

    if ckpt_path.exists() and not force_retrain:
        print(f"  loading checkpoint: {ckpt_path}", file=sys.stderr)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
    else:
        print(f"  training PatchTST for up to {epochs} epochs on "
              f"D[:{split.train_end}] with val on "
              f"D[{split.train_end}:{split.val_end}]", file=sys.stderr)
        D_train = split.D[:split.train_end]
        D_val   = split.D[split.train_end:split.val_end]
        t0 = time.time()
        info = train_patchtst(
            model, D_train, D_val,
            device=device, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, train_stride=train_stride,
            val_stride=cfg.H, patience=patience,
        )
        print(f"  training done in {(time.time()-t0)/60:.1f} min",
              file=sys.stderr)
        torch.save(model.state_dict(), ckpt_path)
        with open(meta_path, "w") as f:
            json.dump({
                "model_id": model_id, "dataset": split.label,
                "config": asdict(cfg), "seed": seed,
                "epochs": epochs, "batch_size": batch_size, "lr": lr,
                "weight_decay": weight_decay, "train_stride": train_stride,
                "patience": patience, "n_params": int(n_params),
                "best_val_mae": info["best_val_mae"],
                "best_epoch": info["best_epoch"],
            }, f, indent=2, default=float)
        print(f"  -> ckpt: {ckpt_path}", file=sys.stderr)
        print(f"  -> meta: {meta_path}", file=sys.stderr)

    starts = list(iter_test_windows(split, L=cfg.L, H=cfg.H, stride=stride))
    if max_windows is not None:
        starts = starts[:max_windows]
    print(f"  rolling-origin windows: {len(starts)}  "
          f"(L={cfg.L}, H={cfg.H}, stride={stride})", file=sys.stderr)

    t0 = time.time()
    y_pred = predict_rolling_origin(
        model, split.D, starts, L=cfg.L, H=cfg.H, device=device,
    )
    y_true = collect_y_true(split.D, starts, cfg.H)
    print(f"  inference done in {(time.time()-t0):.1f} s", file=sys.stderr)

    metric_dict = metrics_at_horizons(y_true, y_pred, split.mase_denom,
                                      horizons=HORIZONS)
    long_df = to_long_dataframe(metric_dict, split.item_ids,
                                model=model_id, dataset=split.label)

    sn = short_name(model_id)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_long = results_dir / f"{sn}_{split.label}.csv"
    long_df.to_csv(out_long, index=False)
    print(f"  -> {out_long}", file=sys.stderr)

    out_npz = results_dir / f"{sn}_{split.label}_tensors.npz"
    np.savez_compressed(
        out_npz, y_pred=y_pred, y_true=y_true,
        window_starts=np.asarray(starts, dtype=np.int64),
        item_ids=np.asarray(split.item_ids),
        L=cfg.L, H=cfg.H, stride=stride, model=model_id, dataset=split.label,
    )
    print(f"  -> {out_npz}", file=sys.stderr)

    summary = (long_df
               .groupby(["model", "dataset", "metric", "h"])["value"]
               .agg(mean="mean", median="median",
                    q25=lambda x: x.quantile(0.25),
                    q75=lambda x: x.quantile(0.75),
                    n="count")
               .reset_index())
    out_sum = results_dir / f"{sn}_{split.label}_summary.csv"
    summary.to_csv(out_sum, index=False)
    print(f"  -> {out_sum}", file=sys.stderr)

    print("\n  Headline (median across channels):", file=sys.stderr)
    print(summary.pivot_table(index="metric", columns="h",
                              values="median").to_string(),
          file=sys.stderr)


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(repo / "data"))
    ap.add_argument("--dataset", default="output_mixture/baseline/seed2025")
    ap.add_argument("--scenario_path", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--model_id", default="patchtst_base")
    ap.add_argument("--out", default=str(
        repo / "results" / "eval" / "baseline_and_scenarios"))
    ap.add_argument("--ckpt_dir", default=str(
        repo / "results" / "eval" / "patchtst_ckpt"))
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=30)
    ap.add_argument("--patch_len", type=int, default=16)
    ap.add_argument("--patch_stride", type=int, default=8)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--no_revin", action="store_true")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--train_stride", type=int, default=8)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="auto",
                    help="'auto' | 'cuda' | 'cpu'")
    ap.add_argument("--force_retrain", action="store_true")
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--max_windows", type=int, default=None)
    args = ap.parse_args()

    cfg = PatchTSTConfig(
        L=args.L, H=args.H,
        patch_len=args.patch_len, stride=args.patch_stride,
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_ff,
        dropout=args.dropout, revin=not args.no_revin,
    )
    device = resolve_device(args.device)
    print(f"  device: {device}", file=sys.stderr)

    if args.scenario_path is not None:
        out_dir = Path(args.scenario_path)
    else:
        out_dir = Path(args.root) / args.dataset
    run(out_dir, args.model_id, Path(args.out), Path(args.ckpt_dir),
        cfg=cfg, stride=args.stride,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, train_stride=args.train_stride,
        patience=args.patience,
        device=device, seed=args.seed,
        max_windows=args.max_windows,
        force_retrain=args.force_retrain,
        label=args.label)


if __name__ == "__main__":
    main()
