"""Mean and 95% Student-t CI over rollouts per model, target, horizon and seasonal lag.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_DEFAULT_IN = _REPO / "results" / "eval" / "network_state_forecast" / \
    "mase_multi.csv"
_DEFAULT_OUT = _REPO / "results" / "eval" / "network_state_forecast"


TRAINED = [
    ("arima_sarima_111_101_7", "ARIMA"),
    ("ets_aaa_7",              "ETS"),
    ("patchtst_base",          "PatchTST"),
]
ZERO_SHOT = [
    ("chronos_t5_base",          "Chronos"),
    ("moirai_1_1_R_base",        "Moirai"),
    ("timesfm_2_0_500m_pytorch", "TimesFM"),
]
TARGETS = ["demand", "backlog", "fill_rate", "edge_util"]
HORIZONS = [1, 7, 14, 30]
M_VALUES = [1, 7, 30]


def student_t_ci(vals, alpha: float = 0.05):
    from scipy import stats
    vals = np.array([v for v in vals
                     if not math.isnan(v) and math.isfinite(v)])
    n = len(vals)
    if n < 2:
        return (float(vals.mean()) if n else float("nan")), float("nan"), n
    mean = vals.mean()
    sem = vals.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return float(mean), float(t * sem), n


def geo_mean(xs):
    xs = np.array([x for x in xs
                   if not math.isnan(x) and math.isfinite(x)])
    return float(np.exp(np.mean(np.log(xs)))) if len(xs) else float("nan")


def fmt(mean: float, hw: float) -> str:
    if math.isnan(mean):
        return "--"
    if hw > 100 or math.isnan(hw):
        return f"{mean:.2g}"
    if abs(mean) > 100:
        return f"{mean:.2g}"
    return f"{mean:.3f}\\,$\\pm$\\,{hw:.3f}"


def build_agg(df: pd.DataFrame, models: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for m in M_VALUES:
            for model_key, model_name in models:
                for h in HORIZONS:
                    sub = df[(df.model == model_key) & (df.target == target)
                             & (df.m == m) & (df.h == h)]
                    if len(sub) == 0:
                        continue
                    mean, hw, n = student_t_ci(sub["mase_mean"].values)
                    rows.append({"target": target, "m": m,
                                 "model": model_name, "h": h,
                                 "mean": mean, "ci_halfwidth": hw, "n": n})
                sub = df[(df.model == model_key) & (df.target == target)
                         & (df.m == m) & (df.h.isin(HORIZONS))]
                if len(sub):
                    piv = sub.pivot(index="rollout", columns="h",
                                    values="mase_mean").dropna()
                    piv = piv[(piv > 0).all(axis=1) & np.isfinite(piv).all(axis=1)]
                    if len(piv):
                        per_rollout_gm = np.exp(np.log(piv).mean(axis=1)).values
                        mean, hw, n = student_t_ci(per_rollout_gm)
                        rows.append({"target": target, "m": m,
                                     "model": model_name, "h": "Agg",
                                     "mean": mean, "ci_halfwidth": hw, "n": n})

            for h in HORIZONS:
                sub = df[(df.target == target) & (df.m == m) & (df.h == h)]
                if len(sub) == 0:
                    continue
                sn = sub.assign(sn_mae=sub["mae_mean"] / sub["mase_mean"])
                per_rollout = sn.groupby("rollout")["sn_mae"] \
                    .median().dropna().values
                if len(per_rollout) == 0:
                    continue
                mean, hw, n = student_t_ci(per_rollout)
                rows.append({"target": target, "m": m,
                             "model": f"SN(m={m}) MAE", "h": h,
                             "mean": mean, "ci_halfwidth": hw, "n": n})
    return pd.DataFrame(rows)


def add_aggregate_column(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (t, m, mdl), g in agg.groupby(["target", "m", "model"]):
        if not mdl.startswith("SN("):
            continue
        means = g["mean"].tolist()
        gm = float(np.mean([x for x in means if math.isfinite(x)]))
        rows.append({"target": t, "m": m, "model": mdl, "h": "Agg",
                     "mean": gm, "ci_halfwidth": float("nan"),
                     "n": g["n"].iloc[0]})
    return pd.concat([agg, pd.DataFrame(rows)], ignore_index=True)


def emit_target_tex(sub: pd.DataFrame, target: str,
                    models: list[tuple[str, str]],
                    n_cohort: int) -> str:
    n_used = int(sub["n"].max()) if len(sub) else 0
    target_tex = target.replace("_", r"\_")
    dropped_note = ""
    if n_used < n_cohort:
        dropped_note = (
            rf" {n_cohort - n_used} rollouts are excluded from this "
            rf"target's CI because MASE is undefined when the series is "
            rf"constant (under-loaded scenarios yield zero backlog / "
            rf"unit fill rate), giving effective $n{{=}}{n_used}$.")
    lines = [
        r"\begin{table}[t]",
        r"\centering\footnotesize",
        rf"\caption{{Univariate MASE on \textbf{{{target_tex}}}, mean $\pm$ "
        rf"95\% Student-$t$ CI over the $n{{=}}{n_cohort}$-rollout cohort."
        rf"{dropped_note} "
        r"\emph{In-domain trained} baselines (ARIMA, ETS, PatchTST) are fit "
        r"per-rollout; foundation models (Chronos, Moirai, TimesFM) run "
        r"\emph{zero-shot}. Agg. is the per-rollout geometric mean across "
        r"horizons, reported as mean $\pm$ 95\% Student-$t$ CI over rollouts.}",
        rf"\label{{tab:combined-ci-{target}}}",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.1}",
        r"\begin{tabular}{@{}l ccccc@{}}",
        r"\toprule",
        r"Model & $h{=}1$ & $h{=}7$ & $h{=}14$ & $h{=}30$ & Agg. \\",
    ]
    for m in M_VALUES:
        lines.append(r"\midrule")
        lines.append(
            rf"\multicolumn{{6}}{{@{{}}l}}"
            rf"{{\textbf{{MASE}} ($m{{=}}{m}$)}} \\")
        for group in (TRAINED, ZERO_SHOT):
            group_rows = []
            for model_key, model_name in group:
                row = model_name
                has_any = False
                for h in HORIZONS + ["Agg"]:
                    r = sub[(sub.model == model_name) & (sub.m == m)
                            & (sub["h"].astype(str) == str(h))]
                    if len(r):
                        has_any = True
                        row += " & " + fmt(float(r["mean"].iloc[0]),
                                            float(r["ci_halfwidth"].iloc[0]))
                    else:
                        row += " & --"
                if has_any:
                    group_rows.append(row + r" \\")
            lines.extend(group_rows)

        sn_key = f"SN(m={m}) MAE"
        sn_row = rf"\emph{{SN($m{{=}}{m}$) MAE}}"
        has_sn = False
        for h in HORIZONS + ["Agg"]:
            r = sub[(sub.model == sn_key) & (sub.m == m)
                    & (sub["h"].astype(str) == str(h))]
            if len(r):
                has_sn = True
                mv = float(r["mean"].iloc[0])
                if abs(mv) < 0.001:
                    sn_row += f" & {mv:.2g}"
                elif abs(mv) < 1:
                    sn_row += f" & {mv:.4f}"
                elif abs(mv) < 100:
                    sn_row += f" & {mv:.2f}"
                else:
                    sn_row += f" & {mv:.1f}"
            else:
                sn_row += " & --"
        if has_sn:
            lines.append(sn_row + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_path", type=Path, default=_DEFAULT_IN,
                    help="path to mase_multi.csv (long-form per-rollout "
                         "MAE/MASE table).")
    ap.add_argument("--out", dest="out_dir", type=Path, default=_DEFAULT_OUT,
                    help="output directory for the CSV and TeX tables.")
    args = ap.parse_args()

    if not args.in_path.exists():
        raise FileNotFoundError(f"missing input: {args.in_path}")
    df = pd.read_csv(args.in_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    models = TRAINED + ZERO_SHOT

    agg = build_agg(df, models)
    full = add_aggregate_column(agg)
    n_cohort = int(df["rollout"].nunique())

    csv_path = args.out_dir / "tab_combined_ci.csv"
    full.to_csv(csv_path, index=False)
    print(f"wrote {csv_path}  ({len(full)} rows)")

    for target in TARGETS:
        sub = full[full.target == target]
        tex_path = args.out_dir / f"tab_combined_ci_{target}.tex"
        tex_path.write_text(emit_target_tex(
            sub, target, models, n_cohort=n_cohort))
        print(f"wrote {tex_path}")


if __name__ == "__main__":
    main()
