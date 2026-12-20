"""Joint versus separate MASE, per rollout and over the cohort.

Usage:
    python eval/mv_summarize_mase.py --configs item3
    python eval/mv_summarize_mase.py --configs item3 --rollouts calibrated --out results/eval/multivariate_forecast/calibrated
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats as st

H = (1, 7, 14, 30); TARGETS = ["demand", "on_hand", "backlog", "edge_util"]
LABEL = {"item3": "per item: D+OH+BL", "item3e": "per item: D+OH+BL + 16 edges", "target": "50 items (16 edges) jointly"}
SE_TOL = {"edge_util": 0.01}


def series(Z, C, t):
    if t == "edge_util":
        if "y_pred_edge" not in Z.files or np.all(np.isnan(Z["y_pred_edge"])): return None
        return Z["y_pred_edge"], Z["y_true_edge"], C["edge_util"]
    ti = [str(x) for x in C["targets"]].index(t)
    if np.all(np.isnan(Z["y_pred"][:, :, ti])): return None
    return Z["y_pred"][:, :, ti], Z["y_true"][:, :, ti], C["X"][:, ti]


def mase_cells(Z, yp, yt, X, h, m, tol):
    ts, stride, L = int(Z["test_start"]), int(Z["stride"]), int(Z["L"])
    yp, yt = yp[:, :h], yt[:, :h]
    W, _, n = yp.shape
    se = np.array([[np.mean(np.abs(X[ts + w * stride - L + m: ts + w * stride, j] - X[ts + w * stride - L: ts + w * stride - m, j]))
                    for j in range(n)] for w in range(W)])
    mae = np.nanmean(np.abs(yt - yp), axis=1)
    ok = se > max(tol, 1e-9)
    return np.where(ok, mae / np.where(ok, se, 1), np.nan)


def coupling(X, ts, L):
    M = X[ts - L:]; M = M[:, M.std(0) > 0]
    if M.shape[1] < 2: return np.nan
    C = np.corrcoef(M.T); return float(np.nanmedian(C[~np.eye(C.shape[0], dtype=bool)]))


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(repo, "data", "predictions", "multivariate_forecast"))
    ap.add_argument("--cohort", default=None, help="text file, one rollout name per line")
    ap.add_argument("--rollouts", nargs="+", default=None, help="rollout names (sub-directories of --root)")
    ap.add_argument("--out", default=os.path.join(repo, "results", "eval", "multivariate_forecast", "cohort"))
    ap.add_argument("--configs", nargs="+", default=["item3", "target"])
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--m", type=int, default=1, help="seasonal period of the MASE normalizer")
    ap.add_argument("--rule", choices=["defined", "frac50"], default="frac50",
                    help="frac50 (default, used for the multivariate table): target varies in >= 50%% of (window, item) cells; defined: count a rollout whenever MASE is defined on some cells (the univariate tables' rule, n=24 for backlog; robustness check)"
                    )
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0)
    if a.rollouts:
        names = list(a.rollouts)
    elif a.cohort:
        names = [l.split()[0] for l in open(a.cohort) if l.strip()]
    else:
        names = sorted(n for n in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, n)) and n != "calibrated")
    rows, missing = [], []
    for name in names:
        d = os.path.join(a.root, name)
        try:
            C = np.load(f"{d}/channels.npz", allow_pickle=True)
            P = {c: np.load(f"{d}/pred_{c}.npz", allow_pickle=True) for c in ["uni"] + a.configs}
        except Exception:
            missing.append(name); continue
        ts, L = int(P["uni"]["test_start"]), int(P["uni"]["L"])
        for t in TARGETS:
            su = series(P["uni"], C, t)
            if su is None: continue
            ypu, ytu, X = su; tol = SE_TOL.get(t, 0.0)
            live_frac = float(np.mean(np.nanstd(ytu, axis=1) > 0)); cpl = coupling(X, ts, L)
            for h in H:
                mu = mase_cells(P["uni"], ypu, ytu, X, h, a.m, tol)
                for c in a.configs:
                    sg = series(P[c], C, t)
                    if sg is None: continue
                    if t == "edge_util" and "y_pred_edge_by_group" in P[c].files:
                        EG = P[c]["y_pred_edge_by_group"]
                        with np.errstate(all="ignore"):
                            mg = np.nanmean(np.stack([mase_cells(P[c], EG[:, :, i], sg[1], X, h, a.m, tol)
                                                      for i in range(EG.shape[2])]), axis=0)
                    else:
                        mg = mase_cells(P[c], sg[0], sg[1], X, h, a.m, tol)
                    ok = np.isfinite(mu) & np.isfinite(mg)
                    if ok.sum() == 0: continue
                    dlt = np.where(ok, mg - mu, np.nan); base = np.nanmean(np.where(ok, mu, np.nan)); W = dlt.shape[0]
                    boots = [np.nanmean(dlt[k]) for k in (rng.integers(0, W, W) for _ in range(a.nboot))]
                    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                    rows.append(dict(rollout=name, target=t, h=h, config=c, live=(live_frac >= 0.5) if a.rule == "frac50" else True, live_frac=live_frac,
                                     coupling=cpl, uni_mase=base, change_pct=100 * np.nanmean(dlt) / base,
                                     sig_better=bool(hi < 0), sig_worse=bool(lo > 0),
                                     win_rate=float(np.mean(mg[ok] < mu[ok])), cells_kept=int(ok.sum()), cells_total=int(ok.size)))
    R = pd.DataFrame(rows); R.to_csv(f"{a.out}/per_rollout.csv", index=False)

    agg = []
    for (t, c, h), g in R[R.live].groupby(["target", "config", "h"]):
        x = g.change_pct.to_numpy(); n = len(x); m = x.mean()
        hw = st.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        agg.append(dict(target=t, config=c, h=h, n_live=n, mean_change_pct=m, ci_lo=m - hw, ci_hi=m + hw,
                        median_change_pct=float(np.median(x)), n_better=int(g.sig_better.sum()), n_worse=int(g.sig_worse.sum())))
    A = pd.DataFrame(agg); A.to_csv(f"{a.out}/cohort.csv", index=False)

    sp = []
    for (t, c, h), g in R[R.live].groupby(["target", "config", "h"]):
        v = g[["coupling", "change_pct"]].dropna()
        if len(v) >= 5 and v.coupling.nunique() > 2:
            rho, p = st.spearmanr(v.coupling, v.change_pct); sp.append(dict(target=t, config=c, h=h, n=len(v), rho=rho, p=p))
    S = pd.DataFrame(sp); S.to_csv(f"{a.out}/coupling_spearman.csv", index=False)


    lines = [f"# Cohort MASE comparison (m={a.m}), inclusion rule '{a.rule}' ({R.rollout.nunique()} of {len(names)} rollouts" + (f"; missing {missing}" if missing else "") + ")", "",
             "Mean over live rollouts of the per-rollout % change in mean MASE vs univariate, Student-t 95% CI across rollouts; "
             "better / worse = rollouts whose window-bootstrap CI excludes 0. Negative = grouping better.", ""]
    for t in TARGETS:
        lines += [f"## {t}", "", "| grouping | n live | h=1 | h=7 | h=14 | h=30 | better / worse (h=1, 7, 14, 30) |", "|---|---|---|---|---|---|---|"]
        for c in a.configs:
            g = A[(A.target == t) & (A.config == c)].set_index("h")
            if g.empty: continue
            cells = [f"{g.loc[h].mean_change_pct:+.1f} [{g.loc[h].ci_lo:+.1f}, {g.loc[h].ci_hi:+.1f}]" for h in H]
            bw = ", ".join(f"{int(g.loc[h].n_better)}/{int(g.loc[h].n_worse)}" for h in H)
            lines.append(f"| {LABEL.get(c, c)} | {int(g.loc[7].n_live)} | " + " | ".join(cells) + f" | {bw} |")
        lines.append("")
    lines += ["## Coupling vs gain (Spearman, live rollouts)", "", "| target | grouping | h | n | rho | p |", "|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        lines.append(f"| {r.target} | {LABEL.get(r.config, r.config)} | {r.h} | {r.n} | {r.rho:+.2f} | {r.p:.3f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
