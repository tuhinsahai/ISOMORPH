"""Per-target dataset directory from a full-state rollout.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import TARGETS, _TARGET_LOADERS


def _write_target_dir(dst: Path, items: list[str], D: np.ndarray) -> None:
    T, C = D.shape
    days = np.repeat(np.arange(T, dtype=np.int32), C)
    itms = np.tile(np.asarray(items, dtype=object), T)
    vals = D.astype(np.float64).ravel()
    pd.DataFrame({"day": days, "item": itms, "demand": vals}) \
        .to_parquet(dst / "daily_records.parquet", index=False)
    np.save(dst / "demand_signals.npy", D.astype(np.float64))
    (dst / "demand_signals_cols.txt").write_text(",".join(items) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True,
                    help="source rollout dir (must contain the relevant "
                         "state files for the chosen target)")
    ap.add_argument("--dst", type=Path, required=True,
                    help="destination target-dataset dir")
    ap.add_argument("--target", choices=list(TARGETS), required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.dst.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.dst} exists; pass --overwrite")
        shutil.rmtree(args.dst)
    args.dst.mkdir(parents=True)

    items, D = _TARGET_LOADERS[args.target](args.src)
    _write_target_dir(args.dst, items, D)

    src_scen = args.src / "scenario.json"
    scen = json.loads(src_scen.read_text()) if src_scen.exists() else {}
    scen["_forecast_target"] = args.target
    scen["_extracted_from"] = str(args.src)
    scen["_n_series"] = len(items)
    (args.dst / "scenario.json").write_text(json.dumps(scen, indent=2))

    print(f"[{args.target}] wrote {args.dst}  "
          f"T={D.shape[0]}  n_series={D.shape[1]}")


if __name__ == "__main__":
    main()
