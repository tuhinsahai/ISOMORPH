"""GIFT-Eval-style aggregate MASE on the baseline rollout.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from snaive import seasonal_denom, seasonal_naive_mae

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data"
RESULT_DIR = REPO / "results" / "eval" / "baseline_and_scenarios"

L = 512
H = 30
STRIDE = 30
SEASONAL_M = 7

DATASETS = ["output_mixture/baseline/seed2025"]
HORIZONS = [1, 7, 14, 30]

MODELS = {
    "Chronos":    "chronos_t5_base_{ds}.csv",
    "Moirai":     "moirai_1_1_R_base_{ds}.csv",
    "TimesFM":    "timesfm_2_0_500m_pytorch_{ds}.csv",
}


def load_demand(ds_dir: Path) -> tuple[np.ndarray, list[str]]:
    item_ids = (ds_dir / "demand_signals_cols.txt").read_text().strip().split(",")
    item_to_col = {iid: j for j, iid in enumerate(item_ids)}
    if (ds_dir / "daily_records.csv").exists():
        dr = pd.read_csv(ds_dir / "daily_records.csv",
                         usecols=["day", "item", "demand"],
                         dtype={"day": np.int32, "demand": np.int64})
    else:
        dr = pd.read_parquet(ds_dir / "daily_records.parquet",
                             columns=["day", "item", "demand"])
    T = int(dr["day"].max() + 1)
    D = np.zeros((T, len(item_ids)), dtype=np.float32)
    D[dr["day"].to_numpy(),
      dr["item"].map(item_to_col).to_numpy(dtype=np.int64)] = \
        dr["demand"].to_numpy(dtype=np.float32)
    return D, item_ids


def model_mae(csv_path: Path) -> dict[int, np.ndarray]:
    df = pd.read_csv(csv_path)
    out = {}
    for h in HORIZONS:
        sub = df[(df["metric"] == "MAE") & (df["h"] == h)]
        sub = sub.sort_values("channel")
        out[h] = sub["value"].to_numpy(dtype=np.float32)
    return out


def gift_aggregate(rel_per_channel: np.ndarray) -> float:
    rel_per_channel = np.maximum(rel_per_channel, 1e-12)
    return float(np.exp(np.log(rel_per_channel).mean()))


def main():
    rows = []
    for ds in DATASETS:
        ds_dir = ROOT / ds
        print(f"\n=== {ds} ===")
        D, item_ids = load_demand(ds_dir)
        T, C = D.shape
        train_end = int(round(T * 0.70))
        val_end = int(round(T * 0.85))
        print(f"  T={T}, C={C}, train_end={train_end}, val_end={val_end}")

        d_seasonal = seasonal_denom(D[:train_end], SEASONAL_M)
        print(f"  seasonal-{SEASONAL_M} denom:  "
              f"min={d_seasonal.min():.3f}  "
              f"mean={d_seasonal.mean():.3f}  max={d_seasonal.max():.3f}")

        sn_mae, n_W = seasonal_naive_mae(D, train_end, val_end,
                                          L=L, H=H, stride=STRIDE,
                                          m=SEASONAL_M,
                                          horizons=HORIZONS)
        print(f"  windows: {n_W}; SN MAE @ h=30 (mean over channels): "
              f"{sn_mae[3].mean():.3f}")
        sn_mase = sn_mae / d_seasonal[None, :]

        for model_name, csv_template in MODELS.items():
            csv_name = csv_template.format(ds=ds)
            csv_path = RESULT_DIR / csv_name
            if not csv_path.exists():
                print(f"  [{model_name}] MISSING {csv_name}")
                continue
            mae_dict = model_mae(csv_path)
            for i, h in enumerate(HORIZONS):
                model_mae_arr = mae_dict[h]
                model_mase = model_mae_arr / d_seasonal
                rel = model_mase / sn_mase[i]
                rel = np.clip(rel, 1e-3, 1e3)
                gift_mase = gift_aggregate(rel)
                rows.append({
                    "dataset": ds,
                    "model":   model_name,
                    "h":       h,
                    "MAE_mean": float(model_mae_arr.mean()),
                    "MASE_seasonal_mean": float(model_mase.mean()),
                    "RelMASE_geom_over_channels": gift_mase,
                })

    out = pd.DataFrame(rows)
    print("\n\n=== Summary (GIFT-style RelMASE = geom mean over channels of "
          "[MAE_model / MAE_SeasonalNaive(m=7)]) ===")
    pivot = out.pivot_table(index=["dataset", "model"], columns="h",
                            values="RelMASE_geom_over_channels")
    print(pivot.round(3).to_string())

    print("\n=== Per-(dataset, model) aggregate over horizons "
          "(geom mean over h ∈ {1,7,14,30}) ===")
    agg = (pivot.apply(lambda r: np.exp(np.log(r).mean()), axis=1)
                 .round(3))
    print(agg.to_string())

    out.to_csv(RESULT_DIR / "gift_style_mase.csv", index=False)
    print(f"\nSaved: {RESULT_DIR / 'gift_style_mase.csv'}")


if __name__ == "__main__":
    main()
