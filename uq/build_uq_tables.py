"""Forward-UQ coverage and wCRPS tables from the outputs of compute_uq_metrics.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_IN = _REPO / "results" / "eval" / "forward_uq"

MODELS = ["Chronos", "Moirai", "TimesFM"]
TARGETS = ["demand", "backlog", "fill_rate", "edge_util"]
HORIZONS = [1, 7, 14, 30]
COVERAGE_P = 80
K = 20

HEAD = [
    r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.1}",
    r"\begin{tabular}{@{}l cccc@{}}",
    r"\toprule",
    r"Model & $h{=}1$ & $h{=}7$ & $h{=}14$ & $h{=}30$ \\",
]
TAIL = [r"\bottomrule", r"\end{tabular}", r"\end{table}"]


def _tex(t: str) -> str:
    return t.replace("_", r"\_")


def _fmt_wcrps(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 0.01 else f"{v:.3f}"


def coverage_table(agg: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[h]",
        r"\centering\footnotesize",
        r"\caption{Empirical coverage of the $[P_{10},P_{90}]$ predictive interval (nominal",
        rf"$80\%$), averaged over $K{{=}}{K}$ scenario rollouts, mean $\pm$ 95\% Student-$t$ CI across scenarios. A calibrated model reports $80\%$; below indicates overconfidence (intervals too narrow), above indicates overcoverage. The forward-UQ ensemble covers these three models.}}",
        r"\label{tab:uq-coverage}",
    ] + HEAD
    sub = agg[agg.nominal_p == COVERAGE_P]
    for i, target in enumerate(TARGETS):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{_tex(target)}}}}} \\")
        for m in MODELS:
            cells = []
            for h in HORIZONS:
                r = sub[(sub.model == m) & (sub.target == target) & (sub.h == h)]
                if len(r):
                    mean = 100 * float(r["mean_coverage"].iloc[0])
                    hw = 100 * float(r["ci_halfwidth"].iloc[0])
                    cells.append(rf"{mean:.1f}\%\,$\pm$\,{hw:.1f}\%")
                else:
                    cells.append("--")
            lines.append(m + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + TAIL) + "\n"


def wcrps_table(wagg: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[h]",
        r"\centering\footnotesize",
        rf"\caption{{Weighted CRPS $\mathrm{{wCRPS}}=\sum_i \mathrm{{CRPS}}_i/\sum_i|y_i|$ of the forward-UQ ensemble ($K{{=}}{K}$ scenario rollouts), per target, model, and horizon; lower is better. Cells are aggregated over all (scenario, window, channel) triples at each horizon. The forward-UQ ensemble covers these three models.}}",
        r"\label{tab:uq-wcrps}",
    ] + HEAD
    for target in TARGETS:
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textbf{{{_tex(target)}}}}} \\")
        for m in MODELS:
            cells = []
            for h in HORIZONS:
                r = wagg[(wagg.model == m) & (wagg.target == target) & (wagg.h == h)]
                cells.append(_fmt_wcrps(float(r["wcrps"].iloc[0])) if len(r) else "--")
            lines.append(m + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + TAIL) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_dir", type=Path, default=_DEFAULT_IN)
    ap.add_argument("--out", dest="out_dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or args.in_dir
    out.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(args.in_dir / "coverage_persample_agg.csv")
    wagg = pd.read_csv(args.in_dir / "crps_persample_wagg.csv")
    (out / "tab_uq_coverage.tex").write_text(coverage_table(agg))
    (out / "tab_uq_wcrps.tex").write_text(wcrps_table(wagg))
    print(f"wrote {out / 'tab_uq_coverage.tex'} and {out / 'tab_uq_wcrps.tex'}")


if __name__ == "__main__":
    main()
