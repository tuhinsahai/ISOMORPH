"""Dataset loading and test-window iteration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pandas as pd


DEST_NODE_DEFAULT = "NewYork"
TARGETS: tuple[str, ...] = ("demand", "backlog", "fill_rate", "edge_util")


@dataclass
class DemandSplit:
    label: str
    item_ids: list[str]
    D: np.ndarray
    train_end: int
    val_end: int
    mase_denom: np.ndarray
    target: str = "demand"

    @property
    def T(self) -> int:
        return self.D.shape[0]

    @property
    def n_items(self) -> int:
        return self.D.shape[1]

    @property
    def test_start(self) -> int:
        return self.val_end


def _read_daily_records(out_dir: Path, cols: list[str]) -> pd.DataFrame:
    csv_path = out_dir / "daily_records.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, usecols=cols,
                           dtype={"day": np.int32})
    return pd.read_parquet(out_dir / "daily_records.parquet",
                           columns=cols).astype({"day": np.int32})


def _pivot(df: pd.DataFrame, value_col: str,
           item_ids: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    if item_ids is None:
        item_ids = sorted(df["item"].unique().tolist())
    item_to_col = {iid: j for j, iid in enumerate(item_ids)}
    T = int(df["day"].max() + 1)
    D = np.zeros((T, len(item_ids)), dtype=np.float32)
    cols = df["item"].map(item_to_col).to_numpy()
    if pd.isna(cols).any():
        raise ValueError(f"unknown items in dataframe (value_col={value_col})")
    D[df["day"].to_numpy(), cols.astype(np.int64)] = \
        df[value_col].to_numpy(dtype=np.float32)
    return item_ids, D


def load_demand(out_dir: Path) -> Tuple[list[str], np.ndarray]:
    cols_path = out_dir / "demand_signals_cols.txt"
    item_ids = cols_path.read_text().strip().split(",") \
        if cols_path.exists() else None
    dr = _read_daily_records(out_dir, ["day", "item", "demand"])
    return _pivot(dr, "demand", item_ids=item_ids)


def load_backlog(out_dir: Path,
                 dest_node: str = DEST_NODE_DEFAULT
                 ) -> Tuple[list[str], np.ndarray]:
    p_pq = out_dir / "backlog_history.parquet"
    p_csv = out_dir / "backlog_history.csv"
    if p_pq.exists():
        bl = pd.read_parquet(p_pq, columns=["day", "node", "item", "backlog"])
    elif p_csv.exists():
        bl = pd.read_csv(p_csv, usecols=["day", "node", "item", "backlog"])
    else:
        raise FileNotFoundError(
            f"backlog_history.{{parquet,csv}} not in {out_dir}")
    bl = bl[bl["node"] == dest_node].copy()
    bl["day"] = bl["day"].astype(np.int32)
    return _pivot(bl, "backlog")


def load_fill_rate(out_dir: Path) -> Tuple[list[str], np.ndarray]:
    dr = _read_daily_records(
        out_dir, ["day", "item", "demand", "served_from_stock"])
    d = dr["demand"].to_numpy(dtype=np.float64)
    s = dr["served_from_stock"].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        fr = np.where(d > 0, s / d, 1.0)
    dr = dr[["day", "item"]].copy()
    dr["fill_rate"] = fr
    return _pivot(dr, "fill_rate")


def load_edge_util(out_dir: Path) -> Tuple[list[str], np.ndarray]:
    util = np.load(out_dir / "edge_utilisation.npy").astype(np.float32)
    E = util.shape[1]
    labels = [f"E{i+1:02d}" for i in range(E)]
    return labels, util


_TARGET_LOADERS: dict[str, Callable[[Path], Tuple[list[str], np.ndarray]]] = {
    "demand":    load_demand,
    "backlog":   load_backlog,
    "fill_rate": load_fill_rate,
    "edge_util": load_edge_util,
}


def load_dataset(out_dir: Path,
                 target: str = "demand",
                 split_train: float = 0.70,
                 split_val: float = 0.15) -> DemandSplit:
    if target not in _TARGET_LOADERS:
        raise ValueError(
            f"unknown target {target!r}; expected one of {TARGETS}")
    item_ids, D = _TARGET_LOADERS[target](Path(out_dir))
    T = D.shape[0]

    train_end = int(round(T * split_train))
    val_end = int(round(T * (split_train + split_val)))

    train = D[:train_end]
    SEASONAL_LAG = 7
    diff = np.abs(train[SEASONAL_LAG:] - train[:-SEASONAL_LAG])
    mase_denom = diff.mean(axis=0).astype(np.float32)
    mase_denom = np.where(mase_denom > 0, mase_denom, 1.0)

    return DemandSplit(
        label=Path(out_dir).name,
        item_ids=item_ids,
        D=D,
        train_end=train_end,
        val_end=val_end,
        mase_denom=mase_denom,
        target=target,
    )


def iter_test_windows(split: DemandSplit, L: int = 512, H: int = 30,
                      stride: int = 30):
    T = split.T
    t = split.test_start
    while t + H <= T:
        if t - L < 0:
            t += stride
            continue
        yield t
        t += stride
