"""
Analyse the results of run_v2.py.

  python analyze_v2.py --res results --out analysis

Produces analysis/tables.xlsx and figures (PNG, 300 dpi):
  * HV and IGD for every run (objectives normalised per task scale over all runs)
  * mean ± std table for every metric
  * Friedman test + mean ranks + Nemenyi CD (blocks = scale x seed)
  * Wilcoxon signed-rank tests with each proposed method as control, Holm-corrected
  * ablation table (each variant vs its main configuration)
  * convergence curves, Pareto-front projections and HV box plots
"""
import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy import stats

PROPOSED = ["K-Means+BSO", "Hybrid GA+BSO"]
METRICS = {  # column: (label, higher is better)
    "makespan": ("Makespan (s)", False), "load_balance": ("Load balance", True),
    "memory_balance": ("Memory balance (%)", True), "hv": ("HV", True), "igd": ("IGD", False),
    "runtime_s": ("Runtime (s)", False)}
ABL_PAIRS = [  # (variant, compared with) -> what the comparison isolates
    ("RandPart+BSO (c=5)", "K-Means+BSO", "K-Means clustering vs random partition"),
    ("BSO", "K-Means+BSO", "Task decomposition off"),
    ("K-Means+BSO (c=3)", "K-Means+BSO", "Number of task clusters c"),
    ("K-Means+BSO (c=7)", "K-Means+BSO", "Number of task clusters c"),
    ("K-Means+BSO (c=10)", "K-Means+BSO", "Number of task clusters c"),
    ("GA (NSGA-II)", "Hybrid GA+BSO", "BSO stage off"),
    ("Hybrid GA+BSO (N_idea=10)", "Hybrid GA+BSO", "Ideas per generation N_idea"),
    ("Hybrid GA+BSO (N_idea=50)", "Hybrid GA+BSO", "Ideas per generation N_idea"),
]
NOT_POP = {"Random", "Round Robin", "Min-Min", "LPT", "K-Means+BSO"}  # no per-generation curve


def to_min(df):
    return np.column_stack([1 - df["load_balance"], df["makespan"], 1 - df["memory_balance"] / 100])


def nd(F):
    return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]


def add_hv_igd(res, fronts):
    out = []
    for n, fr in fronts.groupby("num_tasks"):
        F = to_min(fr)
        lo, hi = F.min(0), F.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        norm = lambda X: (X - lo) / span
        ref_front = nd(norm(F))
        hv, igd = HV(ref_point=np.full(3, 1.1)), IGD(ref_front)
        for (alg, seed), g in fr.groupby(["algorithm", "seed"]):
            P = nd(norm(to_min(g)))
            out.append({"algorithm": alg, "num_tasks": n, "seed": seed, "hv": hv(P), "igd": igd(P)})
    return res.merge(pd.DataFrame(out), on=["algorithm", "num_tasks", "seed"], how="left")


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def a12(x, y, hb):
    x, y = (np.asarray(x), np.asarray(y)) if hb else (-np.asarray(x), -np.asarray(y))
    return ((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y))


def wilcoxon(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.allclose(d, 0):
        return 1.0
    return stats.wilcoxon(x, y, zero_method="zsplit").pvalue


def summary(res, algs):
    rows = []
    for (n, alg), g in res.groupby(["num_tasks", "algorithm"]):
        if alg not in algs:
            continue
        r = {"num_tasks": n, "algorithm": alg}
        for m in METRICS:
            r[METRICS[m][0]] = f"{g[m].mean():.4g} ± {g[m].std():.2g}"
        rows.append(r)
    t = pd.DataFrame(rows)
    t["algorithm"] = pd.Categorical(t["algorithm"], algs, ordered=True)
    return t.sort_values(["num_tasks", "algorithm"])


def friedman(res, algs, alpha=0.05):
    rows = []
    k = len(algs)
    for m, (lab, hb) in METRICS.items():
        piv = res[res.algorithm.isin(algs)].pivot_table(index=["num_tasks", "seed"], columns="algorithm",
                                                         values=m)[algs].dropna()
        N = len(piv)
        chi2, p = stats.friedmanchisquare(*[piv[a] for a in algs])
        ranks = piv.rank(axis=1, ascending=not hb).mean()
        q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
        cd = q * np.sqrt(k * (k + 1) / (6 * N))
        r = {"metric": lab, "blocks": N, "chi2": round(chi2, 2), "p": p, "Nemenyi CD": round(cd, 3)}
        r.update({a: round(ranks[a], 2) for a in algs})
        rows.append(r)
    return pd.DataFrame(rows)


def control_tests(res, algs, alpha=0.05):
    rows = []
    for ctrl in [p for p in PROPOSED if p in algs]:
        others = [a for a in algs if a != ctrl]
        for (n, m) in itertools.product(sorted(res.num_tasks.unique()), METRICS):
            hb = METRICS[m][1]
            piv = res[(res.num_tasks == n)].pivot_table(index="seed", columns="algorithm", values=m)
            if ctrl not in piv:
                continue
            fam = [(o, wilcoxon(piv[ctrl], piv[o]), a12(piv[ctrl], piv[o], hb)) for o in others if o in piv]
            for (o, p, A), pa in zip(fam, holm([f[1] for f in fam])):
                sym = "≈" if pa >= alpha else ("+" if A > 0.5 else "−")
                rows.append({"control": ctrl, "vs": o, "num_tasks": n, "metric": METRICS[m][0],
                             "p": p, "p_holm": pa, "A12": round(A, 3), "result": sym})
    return pd.DataFrame(rows)


def wtl(ct):
    rows = []
    for (c, o, m), g in ct.groupby(["control", "vs", "metric"], sort=False):
        r = g.result.tolist()
        rows.append({"control": c, "vs": o, "metric": m, "W/T/L": f"{r.count('+')}/{r.count('≈')}/{r.count('−')}"})
    return pd.DataFrame(rows)


def ablation(res, alpha=0.05):
    rows = []
    abl_scales = sorted(res[res.group == "ablation"].num_tasks.unique())
    for n in abl_scales:
        for var, base, what in ABL_PAIRS:
            x = res[(res.algorithm == var) & (res.num_tasks == n)].set_index("seed")
            y = res[(res.algorithm == base) & (res.num_tasks == n)].set_index("seed")
            s = x.index.intersection(y.index)
            if len(s) < 2:
                continue
            fam = []
            for m, (lab, hb) in METRICS.items():
                fam.append((lab, x.loc[s, m], y.loc[s, m], wilcoxon(x.loc[s, m], y.loc[s, m]), hb))
            for (lab, xv, yv, p, hb), pa in zip(fam, holm([f[3] for f in fam])):
                A = a12(xv, yv, hb)
                rows.append({"num_tasks": n, "isolates": what, "variant": var, "vs": base, "metric": lab,
                             "variant mean": xv.mean(), "base mean": yv.mean(), "p_holm": pa, "A12 (variant better)": round(A, 3),
                             "result": "≈" if pa >= alpha else ("+" if A > 0.5 else "−")})
    return pd.DataFrame(rows)


def plots(res, fronts, hist, algs, out):
    scales = sorted(res[res.group == "main"].num_tasks.unique())
    show = [scales[len(scales) // 2], scales[-1]] if len(scales) > 1 else scales
    cmap = plt.get_cmap("tab20")
    col = {a: cmap(i) for i, a in enumerate(algs)}
    # convergence
    if len(hist):
        fig, axes = plt.subplots(1, len(show), figsize=(6 * len(show), 4), dpi=300)
        for ax, n in zip(np.atleast_1d(axes), show):
            for a in algs:
                h = hist[(hist.algorithm == a) & (hist.num_tasks == n)]
                if a in NOT_POP or h.empty:
                    continue
                c = h.groupby("generation").agg(evals=("evals", "mean"), F=("best_F", "mean"), s=("best_F", "std"))
                ax.plot(c.evals, c.F, label=a, color=col[a])
                ax.fill_between(c.evals, c.F - c.s, c.F + c.s, color=col[a], alpha=0.15)
            ax.set_title(f"{n:,} tasks"); ax.set_xlabel("Fitness evaluations"); ax.set_ylabel("Best weighted fitness F")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(out, "fig_convergence.png")); plt.close()
    # Pareto-front projections: run with the median HV of each algorithm
    for n in show:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
        r = res[(res.num_tasks == n) & res.algorithm.isin(algs)]
        for a in algs:
            g = r[r.algorithm == a]
            if g.empty:
                continue
            seed = g.iloc[(g.hv - g.hv.median()).abs().argsort().iloc[0]].seed
            f = fronts[(fronts.algorithm == a) & (fronts.num_tasks == n) & (fronts.seed == seed)]
            F = to_min(f); keep = NonDominatedSorting().do(F, only_non_dominated_front=True); f = f.iloc[keep]
            mk = "*" if a in {"Random", "Round Robin", "Min-Min", "LPT"} else "o"
            axes[0].scatter(f.makespan, f.load_balance, s=14, marker=mk, color=col[a], label=a)
            axes[1].scatter(f.makespan, f.memory_balance, s=14, marker=mk, color=col[a], label=a)
        axes[0].set_xlabel("Makespan (s)"); axes[0].set_ylabel("Load balance")
        axes[1].set_xlabel("Makespan (s)"); axes[1].set_ylabel("Memory balance (%)")
        for ax in axes:
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=6, ncol=2)
        fig.suptitle(f"Non-dominated solutions (median-HV run), {n:,} tasks", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_pareto_{n}.png")); plt.close()
    # HV box plots
    fig, axes = plt.subplots(1, len(show), figsize=(6 * len(show), 4), dpi=300)
    for ax, n in zip(np.atleast_1d(axes), show):
        r = res[(res.num_tasks == n)]
        data = [r[r.algorithm == a].hv.values for a in algs]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(algs) + 1)); ax.set_xticklabels(algs)
        ax.set_title(f"{n:,} tasks"); ax.set_ylabel("HV (higher is better)")
        ax.tick_params(axis="x", rotation=60, labelsize=7); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_hv_boxplot.png")); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = pd.read_csv(os.path.join(a.res, "results.csv"))
    fronts = pd.read_csv(os.path.join(a.res, "fronts.csv"))
    hp = os.path.join(a.res, "history.csv")
    hist = pd.read_csv(hp) if os.path.exists(hp) else pd.DataFrame()

    res = add_hv_igd(res, fronts)
    main_algs = [x for x in ["Random", "Round Robin", "Min-Min", "LPT", "GA (NSGA-II)", "SPEA2", "NSGA-III",
                             "MOEA/D", "BSO", "K-Means+BSO", "Hybrid GA+BSO"] if x in set(res.algorithm)]
    main = res[res.algorithm.isin(main_algs)]
    ct = control_tests(main, main_algs)
    with pd.ExcelWriter(os.path.join(a.out, "tables.xlsx")) as w:
        summary(main, main_algs).to_excel(w, sheet_name="Summary (mean ± std)", index=False)
        friedman(main, main_algs).to_excel(w, sheet_name="Friedman ranks + CD", index=False)
        if len(ct):
            ct.pivot_table(index=["control", "vs", "metric"], columns="num_tasks", values="result",
                           aggfunc="first", sort=False).to_excel(w, sheet_name="Wilcoxon (+ ≈ −)")
            wtl(ct).to_excel(w, sheet_name="Win-Tie-Loss", index=False)
            ct.to_excel(w, sheet_name="Wilcoxon details", index=False)
        ab = ablation(res)
        if len(ab):
            ab.to_excel(w, sheet_name="Ablation", index=False)
        res.to_excel(w, sheet_name="All runs (with HV, IGD)", index=False)
    plots(res, fronts, hist, main_algs, a.out)
    print(f"Saved tables and figures to {a.out}/")


if __name__ == "__main__":
    main()
