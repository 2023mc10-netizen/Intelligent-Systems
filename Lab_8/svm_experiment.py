"""Kernel-SVM counterpart of experiment.py (same data, same flight-level split, same scaler).
Run:  python svm_experiment.py
Model: soft-margin SVM, RBF kernel k(a,b)=exp(-gamma*||a-b||^2), fitted with libsvm (dual / kernel trick).
Selection: (C, gamma) chosen on VALIDATION hinge loss only; TEST evaluated once.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC, LinearSVC
from experiment import (generate, split_flights, make_sets, metrics, roc, add_abs, STATE, NAMES, COL,
                        SIM_SEED, SPLIT_SEED, INIT_SEED)

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "figures_svm"); os.makedirs(FIG, exist_ok=True)
C_GRID = [0.1, 1, 10, 100, 1000]
G_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]

def hinge(f, y):                       # mean max(0, 1 - y_s f),  y_s in {-1,+1}
    return float(np.mean(np.maximum(0, 1 - (2 * y - 1) * f)))

def fit(X, y, C, g, kernel="rbf"):
    return SVC(C=C, gamma=g, kernel=kernel, cache_size=1500).fit(X, y)

def ev(m, sets):
    out = {}
    for k, (X, y) in sets.items():
        f = m.decision_function(X)
        r = metrics(y, (f >= 0).astype(float)); r["hinge"] = hinge(f, y)
        r["auc"] = roc(y, f)[2]; r["n"] = int(len(y)); r["counts"] = [int((y == 0).sum()), int((y == 1).sum())]
        out[k] = r
    return out

def grid_search(sets):
    Xtr, ytr = sets["train"]; Xva, yva = sets["val"]
    G = {}
    for C in C_GRID:
        for g in G_GRID:
            m = fit(Xtr, ytr, C, g)
            ftr, fva = m.decision_function(Xtr), m.decision_function(Xva)
            G[(C, g)] = dict(tr_loss=hinge(ftr, ytr), va_loss=hinge(fva, yva), tr_acc=float(np.mean((ftr >= 0) == ytr)),
                             va_acc=float(np.mean((fva >= 0) == yva)), nsv=int(m.n_support_.sum()))
    best = min(G, key=lambda k: G[k]["va_loss"])
    return G, best

def main():
    res = {}
    df = generate(SIM_SEED); split = split_flights(df)
    sets, mu, sd = make_sets(df, split, STATE, np.random.default_rng(SPLIT_SEED + 1))   # identical to logistic run

    # ---------------- main model: RBF-SVM on the 12 spec features
    G, (Cb, gb) = grid_search(sets)
    m = fit(*sets["train"], Cb, gb); e = ev(m, sets)
    res["rbf12"] = dict(C=Cb, gamma=gb, n_support=int(m.n_support_.sum()), eval=e,
                        grid={f"C={c},g={g}": v for (c, g), v in G.items()})
    print("BEST", Cb, gb, "nSV", m.n_support_.sum())
    for k in e: print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in e[k].items() if a in ("acc", "hinge", "auc")}, e[k]["cm"])

    # ---------------- reference models / ablations (each tuned on validation only)
    dfa = add_abs(df); var = {}
    def tuned(name, feats, kernel="rbf"):
        s, _, _ = make_sets(dfa, split, feats, np.random.default_rng(SPLIT_SEED + 1))
        if kernel == "linear":
            best, bm = None, None
            for C in C_GRID:
                mm = LinearSVC(C=C, max_iter=20000, random_state=INIT_SEED).fit(*s["train"])
                l = hinge(mm.decision_function(s["val"][0]), s["val"][1])
                if best is None or l < best: best, bm, bc = l, mm, C
            f = bm.decision_function(s["test"][0]); y = s["test"][1]
            var[name] = dict(C=bc, acc=metrics(y, (f >= 0).astype(float))["acc"], auc=roc(y, f)[2],
                             val_acc=float(np.mean((bm.decision_function(s["val"][0]) >= 0) == s["val"][1])))
        else:
            Gg, (c_, g_) = grid_search(s); mm = fit(*s["train"], c_, g_); ee = ev(mm, s)
            var[name] = dict(C=c_, gamma=g_, acc=ee["test"]["acc"], auc=ee["test"]["auc"], val_acc=ee["val"]["acc"])
        print("VARIANT", name, var[name])
        return s
    tuned("linear SVM, 12 features", STATE, "linear")
    tuned("RBF, 12 features (main)", STATE)
    tuned("RBF, drop x,y,z,psi (8)", ["vx", "vy", "vz", "phi", "theta", "p", "q", "r"])
    s2 = tuned("RBF, phi & r only", ["phi", "r"])
    res["variants"] = var

    # ---------------- noise sweep (hyperparameters fixed to main model's)
    nz = []
    for lvl in [0, 1, 2, 4, 8]:
        dn = generate(SIM_SEED, noise_level=lvl)
        s, _, _ = make_sets(dn, split, STATE, np.random.default_rng(SPLIT_SEED + 1))
        mm = fit(*s["train"], Cb, gb); ee = ev(mm, s)
        nz.append(dict(noise_level=lvl, acc=ee["test"]["acc"], auc=ee["test"]["auc"])); print("NOISE", nz[-1])
    res["noise"] = nz

    # ---------------- learning curve vs number of training flights (fixed C, gamma)
    sizes, reps = [7, 14, 21, 28, 35], 8
    lc = {}
    for s_ in sizes:
        v = []
        for r_ in range(reps):
            rr = np.random.default_rng(1000 * s_ + r_)
            sub = sorted(rr.choice(split["train"], s_, replace=False)) if s_ < 35 else split["train"]
            sb, _, _ = make_sets(df, dict(train=sub, val=split["val"], test=split["test"]), STATE, np.random.default_rng(r_))
            mm = fit(*sb["train"], Cb, gb); f = mm.decision_function(sb["test"][0]); y = sb["test"][1]
            v.append((metrics(y, (f >= 0).astype(float))["acc"], roc(y, f)[2]))
        a = np.array(v); lc[s_] = dict(acc_mean=float(a[:, 0].mean()), acc_std=float(a[:, 0].std()),
                                       auc_mean=float(a[:, 1].mean()), auc_std=float(a[:, 1].std()))
        print("LC", s_, lc[s_])
    res["learning_curve"] = {str(k): v for k, v in lc.items()}

    # ---------------- per-flight diagnostic: is the SVM biased per flight like the logistic model?
    pf = []
    for k in ["val", "test"]:
        for fid in split[k]:
            d = df[(df.flight_id == fid) & df.keep]; X = (d[STATE].to_numpy() - mu) / sd
            pf.append(dict(split=k, flight=int(fid), true_turn=float(d.label.mean()), pred_turn=float((m.decision_function(X) >= 0).mean())))
    res["per_flight"] = pf
    json.dump(res, open(os.path.join(OUT, "svm_results.json"), "w"), indent=1)

    # ================================================================= FIGURES
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    # Fig 3 (SVM analogue): validation curves over C and gamma (SVM has no epochs)
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for j, (xs, xl, key) in enumerate([(C_GRID, "C (log scale)", "C"), (G_GRID, "gamma (log scale)", "g")]):
        keys = [(c, gb) for c in C_GRID] if key == "C" else [(Cb, g) for g in G_GRID]
        for i, (lk, ak, nm) in enumerate([("loss", None, "hinge loss"), ("acc", None, "accuracy")]):
            tr = [G[k]["tr_" + lk] for k in keys]; va = [G[k]["va_" + lk] for k in keys]
            ax[i, j].semilogx(xs, tr, "o-", label="train"); ax[i, j].semilogx(xs, va, "s-", label="validation")
            ax[i, j].axvline(Cb if key == "C" else gb, ls="--", c="k", label="selected (min val hinge)")
            ax[i, j].set_xlabel(xl); ax[i, j].set_ylabel(nm); ax[i, j].legend(fontsize=7)
            ax[i, j].set_title(f"{nm} vs {key} (other hyper-parameter fixed at {'gamma' if key == 'C' else 'C'}={gb if key == 'C' else Cb})")
    fig.suptitle("Figure 3 (SVM) - Validation curves; no epochs exist for a dual-solved kernel SVM"); fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_validation_curves.png"); plt.close(fig)

    # Fig 4 confusion
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a_, (title, ee) in zip(ax, [("RBF-SVM, 12 features", e["test"])]):
        pass
    cm = np.array(e["test"]["cm"]); ax[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set_xticks([0, 1]); ax[0].set_yticks([0, 1]); ax[0].set_xticklabels(["pred STRAIGHT", "pred TURN"]); ax[0].set_yticklabels(["true STRAIGHT", "true TURN"])
    ax[0].set_title(f"RBF-SVM (C={Cb}, gamma={gb})\nacc={e['test']['acc']:.3f}")
    lr = json.load(open(os.path.join(OUT, "results.json")))["eval"]["test"]["cm"]; cm2 = np.array(lr); ax[1].imshow(cm2, cmap="Blues")
    for i in range(2):
        for j in range(2): ax[1].text(j, i, cm2[i, j], ha="center", va="center", fontsize=14, color="white" if cm2[i, j] > cm2.max() / 2 else "black")
    ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1]); ax[1].set_xticklabels(["pred STRAIGHT", "pred TURN"]); ax[1].set_yticklabels(["true STRAIGHT", "true TURN"])
    ax[1].set_title(f"Logistic regression (reference)\nacc={(cm2[0,0]+cm2[1,1])/cm2.sum():.3f}")
    fig.suptitle("Figure 4 (SVM) - Test confusion matrix (GENTLE TURN = 1, decision threshold f(x)=0)"); fig.tight_layout()
    fig.savefig(f"{FIG}/fig4_confusion.png"); plt.close(fig)

    # Fig 5 ROC
    fig, ax = plt.subplots(figsize=(5, 5)); X, y = sets["test"]
    f_, t_, a_ = roc(y, m.decision_function(X)); ax.plot(f_, t_, label=f"RBF-SVM, 12 features (AUC={a_:.3f})")
    for lbl, key in [("Logistic, 12 features", None)]:
        pass
    ax.plot([0, 1], [0, 1], "k:", label="chance"); ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
    ax.legend(loc="lower right"); ax.set_title("Figure 5 (SVM) - Test ROC (score = f(x))"); fig.tight_layout(); fig.savefig(f"{FIG}/fig5_roc.png"); plt.close(fig)

    # Fig 6: decision regions in the (phi, r) plane + support vectors (2-feature RBF model)
    c2, g2 = var["RBF, phi & r only"]["C"], var["RBF, phi & r only"]["gamma"]
    m2 = fit(*s2["train"], c2, g2)
    mu2 = df[df.flight_id.isin(split["train"]) & df.keep][["phi", "r"]].mean().to_numpy(); sd2 = df[df.flight_id.isin(split["train"]) & df.keep][["phi", "r"]].std(ddof=0).to_numpy()
    pg, rg = np.meshgrid(np.linspace(-0.12, 0.12, 300), np.linspace(-0.25, 0.25, 300))
    Z = m2.decision_function(((np.c_[pg.ravel(), rg.ravel()]) - mu2) / sd2).reshape(pg.shape)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].contourf(pg, rg, Z >= 0, levels=[-.5, .5, 1.5], colors=["#cfe0ff", "#ffd0d0"])
    ax[0].contour(pg, rg, Z, levels=[0], colors="k", linewidths=1.5)
    d = df[df.flight_id.isin(split["train"]) & df.keep].sample(4000, random_state=0)
    for lab in (0, 1): ax[0].scatter(d[d.label == lab].phi, d[d.label == lab].r, s=3, c=COL[lab], label=NAMES[lab])
    sv = m2.support_vectors_ * sd2 + mu2; ax[0].scatter(sv[:, 0], sv[:, 1], s=14, facecolors="none", edgecolors="k", lw=.5, label=f"support vectors ({len(sv)})")
    ax[0].set_xlabel("roll phi [rad]"); ax[0].set_ylabel("yaw rate r [rad/s]"); ax[0].legend(markerscale=3, fontsize=7)
    ax[0].set_title(f"RBF decision regions, features (phi, r) only\nC={c2}, gamma={g2}; black line: f=0")
    ax[1].plot([0, 1], [0, 1], "k:"); P = [p for p in pf if p["split"] == "test"]; V = [p for p in pf if p["split"] == "val"]
    ax[1].scatter([p["true_turn"] for p in V], [p["pred_turn"] for p in V], c="tab:orange", label="validation flights")
    ax[1].scatter([p["true_turn"] for p in P], [p["pred_turn"] for p in P], c="tab:green", label="test flights")
    ax[1].set_xlabel("true GENTLE-TURN fraction of flight"); ax[1].set_ylabel("predicted GENTLE-TURN fraction"); ax[1].legend()
    ax[1].set_title("Main RBF-SVM (12 features): per-flight bias check")
    fig.suptitle("Figure 6 (SVM) - Where the kernel boundary lies, and per-flight behaviour"); fig.tight_layout(); fig.savefig(f"{FIG}/fig6_decision_regions.png"); plt.close(fig)

    # Fig 7
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, lbl in [("acc", "test accuracy"), ("auc", "test ROC-AUC")]:
        ax.errorbar(sizes, [lc[s_][key + "_mean"] for s_ in sizes], yerr=[lc[s_][key + "_std"] for s_ in sizes], marker="o", capsize=3, label=lbl)
    ax.set_xlabel("training flights [count]"); ax.set_ylabel("score"); ax.set_xticks(sizes); ax.legend()
    ax.set_title(f"Figure 7 (SVM) - Learning curve (mean +/- std, {reps} subsets)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig7_flights_learning_curve.png"); plt.close(fig)
    print("DONE")

if __name__ == "__main__":
    main()