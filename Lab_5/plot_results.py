#!/usr/bin/env python3
"""
plot_results.py - turn bench_hmm.py results into static graphs (PNG + one PDF).

Reads  <folder>/<exp>_results.xlsx  (sheet "raw"; falls back to <exp>_raw.csv)
for exp in grid / particles / agents, searching the folder and its sub-folders.

    python plot_results.py --in results
    python plot_results.py --in results --out my_graphs --exp grid,particles

Graphs (only those the data supports are drawn)
  grid       error_vs_grid_size.png, accuracy_vs_grid_size.png (path / position / exact-cell %)
  particles  particles_error.png, particles_accuracy.png, particles_runtime.png
  agents     agents_error.png, agents_accuracy.png
Accuracy graphs are in percent: path accuracy = 100 x (1 - path error / route length).
  grid/any   runtime_vs_grid_size.png, exact_hmm_limit.png
Error bars are +/- 1 standard error over trials (and test cases).
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

STYLE = {  # label -> (colour, linestyle, marker)
    "hmm_smooth": ("tab:green", "-", "o"),
    "hmm_filter": ("tab:blue", "-", "s"),
    "pf": ("tab:orange", "-", "^"),
    "kalman": ("tab:purple", "-", "d"),
    "centroid": ("0.45", "--", None),
    "chance": ("0.7", ":", None),
}
NAMES = {"hmm_smooth": "HMM smoother", "hmm_filter": "HMM filter", "pf": "Particle filter",
         "kalman": "Kalman filter", "centroid": "always guess map centre", "chance": "random guess (chance)"}
ORDER = ["hmm_smooth", "hmm_filter", "pf", "kalman", "centroid", "chance"]
INSTANCE = ["H", "W", "case", "agents", "trial"]


# --------------------------------------------------------------------------- #
def load(folder, exp):
    hits = sorted(glob.glob(os.path.join(folder, "**", f"{exp}_results.xlsx"), recursive=True))
    if hits:
        try:
            return pd.read_excel(hits[0], sheet_name="raw")
        except Exception as e:  # missing openpyxl, corrupt file ...
            print(f"  could not read {hits[0]} ({e}); trying CSV")
    hits = sorted(glob.glob(os.path.join(folder, "**", f"{exp}_raw.csv"), recursive=True))
    return pd.read_csv(hits[0]) if hits else None


def prepare(raw):
    d = raw[(raw.status == "ok") & raw.mean_err.notna()].copy()
    d["gsize"] = d.H.astype(int).astype(str) + "x" + d.W.astype(int).astype(str)
    d["area"] = d.H * d.W
    ch = d[d.algo == "chance"][INSTANCE + ["mean_err"]].rename(columns={"mean_err": "chance_err"})
    ce = d[d.algo == "centroid"][INSTANCE + ["mean_err"]].rename(columns={"mean_err": "centroid_err"})
    d = d.merge(ch, on=INSTANCE, how="left").merge(ce, on=INSTANCE, how="left")
    d["skill"] = 1 - d.mean_err / d.chance_err          # 0 = chance, 1 = perfect
    if "acc_path_pct" not in d or d.acc_path_pct.isna().all():
        if "path_len" in d and d.path_len.notna().any():
            d["acc_path_pct"] = 100 * (1 - d.track_err / d.path_len).clip(lower=0)
            d["acc_pos_pct"] = 100 * (1 - d.mean_err / d.path_len).clip(lower=0)
        else:
            sys.exit("these results have no path-length columns - re-run the experiment with the current bench_hmm.py")
    if "hit_pct" not in d:
        d["hit_pct"] = 100 * d.hit_rate
    d["rel_centre"] = d.mean_err / d.centroid_err       # <1 beats guessing the map centre
    return d


def stat(d, by, col):
    g = d.groupby(by, dropna=False)[col]
    out = pd.DataFrame({"m": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.count()), "n": g.count()})
    out["se"] = out["se"].fillna(0.0)
    return out.reset_index()


def label(algo, particles=None):
    return NAMES.get(algo, algo) + (f" ({int(particles):,})" if algo == "pf" and pd.notna(particles) else "")


def sizes_sorted(d):
    return list(d.drop_duplicates("gsize").sort_values("area")["gsize"])


def plot_lines(ax, d, xcol, ycol, xs, algos, pf_particles=None):
    for a in algos:
        sub = d[d.algo == a]
        if pf_particles is not None and a == "pf":
            sub = sub[sub.particles == pf_particles]
        if sub.empty:
            continue
        s = stat(sub, [xcol], ycol).set_index(xcol).reindex(xs)
        c, ls, mk = STYLE[a]
        x = np.arange(len(xs))
        ax.errorbar(x, s.m, yerr=s.se, color=c, ls=ls, marker=mk, ms=5, lw=1.6, capsize=2,
                    label=label(a, pf_particles))
    ax.set_xticks(np.arange(len(xs))); ax.set_xticklabels(xs, rotation=35, ha="right", fontsize=8)


def finish(fig, name, outdir, pdf, title=None):
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path)
    return path


def algos_present(d, extra=()):
    return [a for a in ORDER if a in set(d.algo) | set(extra)]


# --------------------------------------------------------------------------- #
def graphs_grid(d, outdir, pdf):
    k = int(d.agents.min())
    g = d[d.agents == k]
    xs = sizes_sorted(g)
    pf_vals = sorted(g[g.algo == "pf"].particles.dropna().unique())
    pf_m = pf_vals[0] if pf_vals else None
    algos = algos_present(g)
    cases = sorted(g.case.unique(), key=str)
    ntr = int(g.groupby(["gsize", "case", "algo"]).trial.nunique().max())

    fig, axs = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.2), sharey=False, squeeze=False)
    for ax, c in zip(axs[0], cases):
        plot_lines(ax, g[g.case == c], "gsize", "mean_err", xs, algos, pf_m)
        ax.set_title({"1": "case 1: no overlap", "2": "case 2: crossover", "3": "case 3: near start/goal"}.get(str(c), f"case {c}"), fontsize=10)
        ax.set_ylabel("mean position error (cells)"); ax.grid(alpha=.3)
    axs[0][0].legend(fontsize=7)
    finish(fig, "error_vs_grid_size.png", outdir, pdf, f"Position error vs grid size ({k} agents, {ntr} trial(s) per point, 25% obstacles)")

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, col, ttl in zip(axs, ("acc_path_pct", "acc_pos_pct", "hit_pct"),
                            ("Path accuracy (%)", "Position accuracy (%)", "Exact-cell hits (% of steps)")):
        plot_lines(ax, g, "gsize", col, xs, algos, pf_m)
        ax.set_ylim(-2, 102); ax.set_ylabel(ttl); ax.set_title(ttl, fontsize=10); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    finish(fig, "accuracy_vs_grid_size.png", outdir, pdf,
           "Accuracy vs grid size (path accuracy = 100% x (1 - path error / route length); dashed = baselines)")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    plot_lines(ax, g, "gsize", "time_s", xs, [a for a in algos if a in ("hmm_smooth", "hmm_filter", "pf", "kalman")], pf_m)
    ax.set_yscale("log"); ax.set_ylabel("run time per instance (s, log)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    ax.set_title("Run time vs grid size (HMM smoother time includes the filter pass)")
    finish(fig, "runtime_vs_grid_size.png", outdir, pdf)


def graphs_particles(d, outdir, pdf):
    k = int(d.agents.min())
    g = d[d.agents == k]
    pf = g[g.algo == "pf"]
    if pf.particles.nunique() < 2:
        return
    sizes = sizes_sorted(pf)
    cmap = plt.get_cmap("viridis")
    cols = {s: cmap(i / max(1, len(sizes) - 1) * 0.9) for i, s in enumerate(sizes)}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for s in sizes:
        st_ = stat(pf[pf.gsize == s], ["particles"], "mean_err")
        a1.errorbar(st_.particles, st_.m, yerr=st_.se, color=cols[s], marker="o", capsize=2, label=s)
        ref = g[(g.gsize == s) & (g.algo == "centroid")].mean_err.mean()
        a1.axhline(ref, color=cols[s], ls="--", lw=0.8, alpha=.7)
        st2 = stat(pf[pf.gsize == s], ["particles"], "rel_centre")
        a2.errorbar(st2.particles, st2.m, yerr=st2.se, color=cols[s], marker="o", capsize=2, label=s)
    a1.set_xscale("log"); a1.set_xlabel("number of particles"); a1.set_ylabel("mean position error (cells)")
    a1.set_title("PF error vs particles (dashed = always guess map centre)", fontsize=9); a1.grid(alpha=.3, which="both")
    a1.legend(title="grid", fontsize=7)
    a2.axhline(1.0, color="k", ls="--", lw=1)
    a2.set_xscale("log"); a2.set_xlabel("number of particles"); a2.set_ylabel("PF error / map-centre-guess error")
    a2.set_title("Relative error (below 1.0 = better than guessing the centre)", fontsize=9); a2.grid(alpha=.3, which="both")
    finish(fig, "particles_error.png", outdir, pdf, f"Particle-count sweep ({k} agents)")

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for s in sizes:
        st_ = stat(pf[pf.gsize == s], ["particles"], "acc_path_pct")
        ax.errorbar(st_.particles, st_.m, yerr=st_.se, color=cols[s], marker="o", capsize=2, label=s)
        ref = g[(g.gsize == s) & (g.algo == "centroid")].acc_path_pct.mean()
        ax.axhline(ref, color=cols[s], ls="--", lw=0.8, alpha=.7)
    ax.set_xscale("log"); ax.set_ylim(-2, 102); ax.set_xlabel("number of particles"); ax.set_ylabel("path accuracy (%)")
    ax.set_title("PF path accuracy vs particles (dashed = always guess map centre)", fontsize=9)
    ax.grid(alpha=.3, which="both"); ax.legend(title="grid", fontsize=7)
    finish(fig, "particles_accuracy.png", outdir, pdf)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for s in sizes:
        st_ = stat(pf[pf.gsize == s], ["particles"], "time_s")
        ax.plot(st_.particles, st_.m, color=cols[s], marker="o", label=s)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of particles"); ax.set_ylabel("run time per instance (s)")
    ax.grid(alpha=.3, which="both"); ax.legend(title="grid", fontsize=7); ax.set_title("Particle filter run time")
    finish(fig, "particles_runtime.png", outdir, pdf)


def graphs_agents(d, outdir, pdf):
    if d.agents.nunique() < 2:
        return
    sizes = sizes_sorted(d)
    ks = sorted(d.agents.unique())
    pf_vals = sorted(d[d.algo == "pf"].particles.dropna().unique())
    pf_m = pf_vals[-1] if pf_vals else None
    algos = algos_present(d)
    for col, ylabel, name, ttl in (("mean_err", "mean position error (cells)", "agents_error.png", "Error vs number of agents"),
                                   ("acc_path_pct", "path accuracy (%)", "agents_accuracy.png", "Path accuracy vs number of agents")):
        fig, axs = plt.subplots(1, len(sizes), figsize=(4.6 * len(sizes), 4.2), squeeze=False)
        for ax, s in zip(axs[0], sizes):
            sub = d[d.gsize == s]
            for a in algos:
                ss = sub[sub.algo == a]
                if a == "pf" and pf_m is not None:
                    ss = ss[ss.particles == pf_m]
                if ss.empty:
                    continue
                st_ = stat(ss, ["agents"], col)
                c, ls, mk = STYLE[a]
                ax.errorbar(st_.agents, st_.m, yerr=st_.se, color=c, ls=ls, marker=mk, ms=5, capsize=2, label=label(a, pf_m))
            ax.set_title(s); ax.set_xlabel("number of agents (K)"); ax.set_xticks(ks); ax.grid(alpha=.3)
            if col == "acc_path_pct":
                ax.set_ylim(-2, 102)
        axs[0][0].set_ylabel(ylabel); axs[0][0].legend(fontsize=7)
        finish(fig, name, outdir, pdf, ttl)


def graph_hmm_limit(d, outdir, pdf):
    h = d[d.algo.isin(["hmm_filter", "hmm_smooth"]) & d.states.notna()]
    if h.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for a, mk in (("hmm_filter", "s"), ("hmm_smooth", "o")):
        sub = h[h.algo == a]
        if sub.empty:
            continue
        s = sub.groupby(["states"]).time_s.mean().reset_index().sort_values("states")
        ax.plot(s.states, s.time_s, marker=mk, color=STYLE[a][0], label=NAMES[a])
    for cap, txt in ((25e6, "default filter cap"), (3e6, "default smoother cap")):
        ax.axvline(cap, color="r", ls=":", lw=1); ax.text(cap, 0.02, " " + txt, rotation=90, va="bottom", fontsize=7, color="r", transform=ax.get_xaxis_transform())
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("joint states  (free cells ^ agents)"); ax.set_ylabel("run time per instance (s)")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8); ax.set_title("Exact HMM cost: where the state space becomes the limit")
    finish(fig, "exact_hmm_limit.png", outdir, pdf)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="results", help="folder with the benchmark results")
    ap.add_argument("--out", default=None, help="graph folder (default <in>/graphs)")
    ap.add_argument("--exp", default="grid,particles,agents")
    a = ap.parse_args()
    outdir = a.out or os.path.join(a.inp, "graphs")
    os.makedirs(outdir, exist_ok=True)
    made = 0
    with PdfPages(os.path.join(outdir, "all_graphs.pdf")) as pdf:
        for exp in a.exp.split(","):
            raw = load(a.inp, exp)
            if raw is None:
                print(f"[{exp}] no results found in {a.inp}")
                continue
            d = prepare(raw)
            if d.empty or "chance" not in set(d.algo):
                print(f"[{exp}] no usable rows")
                continue
            print(f"[{exp}] {len(d)} rows")
            if exp == "grid" and d.gsize.nunique() > 0:
                graphs_grid(d, outdir, pdf); graph_hmm_limit(d, outdir, pdf); made += 1
            elif exp == "particles":
                graphs_particles(d, outdir, pdf); made += 1
            elif exp == "agents":
                graphs_agents(d, outdir, pdf); made += 1
    if made == 0:
        sys.exit("nothing to plot - run an experiment first")
    print(f"done -> {outdir}  (all_graphs.pdf has every figure)")


if __name__ == "__main__":
    main()