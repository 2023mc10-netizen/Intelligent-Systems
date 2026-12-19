"""Leakage-free logistic-regression pipeline for STRAIGHT vs GENTLE TURN.
Everything (model, Adam, metrics, ROC) is written in NumPy so the maths is visible.
Run:  python experiment.py
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim import generate, simulate_flight, STATE, CFG

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
SIM_SEED, SPLIT_SEED, INIT_SEED = 42, 0, 1
HP = dict(lr=1e-3, bs=64, max_ep=200, lam=1e-4, patience=15)
NAMES = ["STRAIGHT", "GENTLE TURN"]
COL = {0: "tab:blue", 1: "tab:red"}

# ----------------------------------------------------------------- maths
def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))

def bce_logits(z, y):
    """Stable BCE: max(z,0) - z*y + log(1+exp(-|z|))  (= -y log s - (1-y) log(1-s))."""
    return np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))

def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp = np.sum((y == 0) & (yh == 0)), np.sum((y == 0) & (yh == 1))
    fn, tp = np.sum((y == 1) & (yh == 0)), np.sum((y == 1) & (yh == 1))
    def prf(tp_, fp_, fn_):
        pr = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        rc = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return dict(acc=float((tp + tn) / len(y)), cm=[[int(tn), int(fp)], [int(fn), int(tp)]],
                straight=prf(tn, fn, fp), turn=prf(tp, fp, fn))   # (precision, recall, F1)

def roc(y, s):
    o = np.argsort(-s, kind="mergesort"); y, s = y[o], s[o]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps, fps = np.cumsum(y)[distinct], (1 + distinct) - np.cumsum(y)[distinct]
    tpr, fpr = np.r_[0, tps / y.sum()], np.r_[0, fps / (len(y) - y.sum())]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))

# ------------------------------------------------------------ data & split
def split_flights(df, seed=SPLIT_SEED, n=(35, 7, 8)):
    """Flight-level split, stratified on each flight's GENTLE-TURN fraction."""
    rng = np.random.default_rng(seed)
    frac = df[df.keep].groupby("flight_id").label.mean().sort_values()
    ids = frac.index.to_numpy()
    tr, pool = [], []
    for g in np.array_split(ids, 5):                  # 5 strata of 10 flights
        g = rng.permutation(g)
        k = int(round(len(g) * n[0] / sum(n)))
        tr += list(g[:k]); pool += list(g[k:])
    pool = rng.permutation(pool)
    return dict(train=sorted(tr), val=sorted(pool[:n[1]]), test=sorted(pool[n[1]:n[1] + n[2]]))

def add_abs(df):
    df = df.copy(); df["abs_phi"], df["abs_r"] = df.phi.abs(), df.r.abs(); return df

def make_sets(df, split, feats, rng):
    sets = {}
    for k, ids in split.items():
        d = df[df.flight_id.isin(ids) & df.keep]
        d = d.iloc[rng.permutation(len(d))]           # shuffle rows within split
        sets[k] = (d[feats].to_numpy(float), d.label.to_numpy(float))
    mu = sets["train"][0].mean(0); sd = sets["train"][0].std(0); sd[sd == 0] = 1.0   # TRAIN only
    sc = {k: ((X - mu) / sd, y) for k, (X, y) in sets.items()}
    return sc, mu, sd

# ----------------------------------------------------------------- model
def train(Xtr, ytr, Xva, yva, lr=HP["lr"], bs=HP["bs"], max_ep=HP["max_ep"], lam=HP["lam"],
          patience=HP["patience"], seed=INIT_SEED):
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape
    w, b = rng.normal(0, 0.01, d), 0.0
    mw, vw, mb, vb, t = np.zeros(d), np.zeros(d), 0.0, 0.0, 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    H = {k: [] for k in ["tr_loss", "va_loss", "tr_acc", "va_acc"]}
    best, bw, bb, bep, wait, reason = np.inf, w.copy(), b, 0, 0, "max epochs reached"
    for ep in range(1, max_ep + 1):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb, yb = Xtr[idx], ytr[idx]
            err = sigmoid(xb @ w + b) - yb                 # dL/dz for BCE+sigmoid
            gw, gb = xb.T @ err / len(idx) + lam * w, err.mean()   # L2 on w only
            t += 1
            mw, vw = b1 * mw + (1 - b1) * gw, b2 * vw + (1 - b2) * gw ** 2
            mb, vb = b1 * mb + (1 - b1) * gb, b2 * vb + (1 - b2) * gb ** 2
            c1, c2 = 1 - b1 ** t, 1 - b2 ** t
            w = w - lr * (mw / c1) / (np.sqrt(vw / c2) + eps)
            b = b - lr * (mb / c1) / (np.sqrt(vb / c2) + eps)
        ztr, zva = Xtr @ w + b, Xva @ w + b
        H["tr_loss"].append(bce_logits(ztr, ytr)); H["va_loss"].append(bce_logits(zva, yva))
        H["tr_acc"].append(np.mean((ztr >= 0) == ytr)); H["va_acc"].append(np.mean((zva >= 0) == yva))
        if H["va_loss"][-1] < best - 1e-9:
            best, bw, bb, bep, wait = H["va_loss"][-1], w.copy(), b, ep, 0
        else:
            wait += 1
            if wait >= patience:
                reason = f"early stopping (no val-loss improvement for {patience} epochs)"; break
    return dict(w=bw, b=bb, best_epoch=bep, epochs_run=ep, reason=reason, hist=H)

def predict(w, b, X): return sigmoid(X @ w + b)

def evaluate(m, sets):
    out = {}
    for k, (X, y) in sets.items():
        p = predict(m["w"], m["b"], X)
        r = metrics(y, p); r["loss"] = float(bce_logits(X @ m["w"] + m["b"], y))
        r["auc"] = roc(y, p)[2]; r["n"] = int(len(y)); r["counts"] = [int((y == 0).sum()), int((y == 1).sum())]
        out[k] = r
    return out

# ------------------------------------------------------------------- main
def main():
    res = {}
    # ---- 1. data -------------------------------------------------------
    df = generate(SIM_SEED)
    df.to_csv(os.path.join(OUT, "trajectories.csv"), index=False)          # full chronological
    split = split_flights(df)
    sp_of = {f: k for k, v in split.items() for f in v}
    dk = df[df.keep].copy(); dk["split"] = dk.flight_id.map(sp_of)
    parts = [dk[dk.split == k].iloc[np.random.default_rng(5).permutation((dk.split == k).sum())]
             for k in ["train", "val", "test"]]
    pd.concat(parts)[STATE + ["label", "flight_id", "time", "split"]].to_csv(
        os.path.join(OUT, "dataset.csv"), index=False)                     # shuffled model inputs

    # ---- 2. checks -----------------------------------------------------
    sets_ids = [set(v) for v in split.values()]
    chk = dict(
        all_finite=bool(np.isfinite(df[STATE].to_numpy()).all()),
        labels_valid=bool(set(df.label.unique()) <= {0, 1}),
        flights_disjoint=bool(not (sets_ids[0] & sets_ids[1] or sets_ids[0] & sets_ids[2] or sets_ids[1] & sets_ids[2])),
        both_classes_every_split=bool(all(dk[dk.split == k].label.nunique() == 2 for k in split)),
        both_modes_every_flight=bool((df.groupby("flight_id").label.nunique() == 2).all()),
        flight_duration_range_s=[float(df.groupby("flight_id").time.max().min()), float(df.groupby("flight_id").time.max().max())],
    )
    step = np.hypot(np.diff(df.x), np.diff(df.y))[np.diff(df.flight_id) == 0]
    chk["max_xy_step_m"] = float(step.max()); chk["max_possible_step_m"] = 5 * CFG["dt"]
    chk["smooth_paths"] = bool(step.max() <= 5 * CFG["dt"] + 1e-9)
    tot = dk.groupby("label").size()
    chk["total_kept_samples"] = {"STRAIGHT": int(tot[0]), "GENTLE_TURN": int(tot[1])}
    dur = df[df.keep].groupby("label").size() * CFG["dt"]
    chk["total_duration_s"] = {"STRAIGHT": float(dur[0]), "GENTLE_TURN": float(dur[1])}
    res["checks"] = chk; res["split"] = {k: [int(i) for i in v] for k, v in split.items()}
    print("CHECKS", json.dumps(chk, indent=1)); print("SPLIT", res["split"])

    # ---- 3. baseline model (12 features) -------------------------------
    rng = np.random.default_rng(SPLIT_SEED + 1)
    sets, mu, sd = make_sets(df, split, STATE, rng)
    m = train(*sets["train"], *sets["val"])
    ev = evaluate(m, sets)
    res["model"] = dict(best_epoch=m["best_epoch"], epochs_run=m["epochs_run"], reason=m["reason"],
                        best_val_acc_epoch=int(np.argmax(m["hist"]["va_acc"]) + 1),
                        w=dict(zip(STATE, map(float, m["w"]))), b=float(m["b"]), hp=HP,
                        seeds=dict(sim=SIM_SEED, split=SPLIT_SEED, init=INIT_SEED))
    res["eval"] = ev
    np.savez(os.path.join(OUT, "model_base.npz"), w=m["w"], b=m["b"], mu=mu, sd=sd)
    print("MODEL", {k: res["model"][k] for k in ["best_epoch", "epochs_run", "reason", "best_val_acc_epoch"]})
    for k in ev: print(k, ev[k])
    print("WEIGHTS", res["model"]["w"], res["model"]["b"])

    # ---- 4. extension: add |phi|, |r| (non-linear features) ------------
    dfa = add_abs(df); F2 = STATE + ["abs_phi", "abs_r"]
    sets2, mu2, sd2 = make_sets(dfa, split, F2, np.random.default_rng(SPLIT_SEED + 1))
    m2 = train(*sets2["train"], *sets2["val"]); ev2 = evaluate(m2, sets2)
    np.savez(os.path.join(OUT, "model_abs.npz"), w=m2["w"], b=m2["b"], mu=mu2, sd=sd2)
    res["ext_abs"] = dict(best_epoch=m2["best_epoch"], eval=ev2, w=dict(zip(F2, map(float, m2["w"]))))
    print("EXT |phi|,|r|:", {k: (round(v["acc"], 4), round(v["auc"], 4)) for k, v in ev2.items()})
    print("EXT weights", res["ext_abs"]["w"])

    # ---- 5. extension: measurement noise -------------------------------
    nres = []
    for lvl in [0, 1, 2, 4, 8]:
        dn = add_abs(generate(SIM_SEED, noise_level=lvl))
        row = dict(noise_level=lvl)
        for tag, F in [("linear", STATE), ("with_abs", F2)]:
            s_, _, _ = make_sets(dn, split, F, np.random.default_rng(SPLIT_SEED + 1))
            mm = train(*s_["train"], *s_["val"]); e = evaluate(mm, s_)
            row[tag] = dict(acc=e["test"]["acc"], auc=e["test"]["auc"])
        nres.append(row); print("NOISE", row)
    res["noise"] = nres

    # ---- 6. learning-curve experiment (flight-level subsets) -----------
    sizes, reps = [7, 14, 21, 28, 35], 8
    lc = {s: [] for s in sizes}
    Xva, yva = sets["val"]; Xte, yte = sets["test"]
    for s in sizes:
        for r_ in range(reps):
            rr = np.random.default_rng(1000 * s + r_)
            sub = sorted(rr.choice(split["train"], s, replace=False)) if s < 35 else split["train"]
            sb, _, _ = make_sets(df, dict(train=sub, val=split["val"], test=split["test"]), STATE,
                                 np.random.default_rng(r_))
            mm = train(*sb["train"], *sb["val"], seed=r_)
            p = predict(mm["w"], mm["b"], sb["test"][0]); yy = sb["test"][1]
            lc[s].append((metrics(yy, p)["acc"], roc(yy, p)[2], len(sb["train"][1])))
        a = np.array(lc[s]); print("LC", s, a[:, 0].mean().round(4), a[:, 1].mean().round(4))
    res["learning_curve"] = {str(s): dict(acc_mean=float(np.mean([x[0] for x in v])), acc_std=float(np.std([x[0] for x in v])),
                                          auc_mean=float(np.mean([x[1] for x in v])), auc_std=float(np.std([x[1] for x in v])),
                                          n_samples=float(np.mean([x[2] for x in v]))) for s, v in lc.items()}

    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    # ================================================================ FIGURES
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    # Fig 1 trajectories
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for j, fid in enumerate([0, 1]):
        d = df[df.flight_id == fid]
        for lab in (0, 1):
            first = True
            run = np.split(np.arange(len(d)), np.where(np.diff(d.label.to_numpy()) != 0)[0] + 1)
            for ix in run:
                if d.label.iloc[ix[0]] != lab: continue
                ix = np.r_[ix, min(ix[-1] + 1, len(d) - 1)]
                ax[0, j].plot(d.x.iloc[ix], d.y.iloc[ix], c=COL[lab], lw=2, label=NAMES[lab] if first else None)
                ax[1, j].plot(d.time.iloc[ix], d.z.iloc[ix], c=COL[lab], lw=2, label=NAMES[lab] if first else None)
                first = False
        ax[0, j].plot(d.x.iloc[0], d.y.iloc[0], "ko", label="start")
        ax[0, j].set_aspect("equal"); ax[0, j].set_xlabel("x [m]"); ax[0, j].set_ylabel("y [m]")
        ax[0, j].set_title(f"Flight {fid}: x-y path"); ax[0, j].legend()
        ax[1, j].set_xlabel("time [s]"); ax[1, j].set_ylabel("altitude z [m]")
        ax[1, j].set_ylim(d.z.mean() - 2, d.z.mean() + 2); ax[1, j].set_title(f"Flight {fid}: altitude (2 m window)"); ax[1, j].legend()
    fig.suptitle("Figure 1 - Example chronological trajectories coloured by commanded mode"); fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_trajectories.png"); plt.close(fig)

    # Fig 2 class distribution
    fig, ax = plt.subplots(figsize=(6.5, 4)); xs = np.arange(3)
    for lab, off in [(0, -0.2), (1, 0.2)]:
        c = [ev[k]["counts"][lab] for k in ["train", "val", "test"]]
        tot_ = [sum(ev[k]["counts"]) for k in ["train", "val", "test"]]
        b_ = ax.bar(xs + off, c, 0.4, color=COL[lab], label=NAMES[lab])
        for rect, ci, ti in zip(b_, c, tot_):
            ax.text(rect.get_x() + 0.2, ci, f"{ci}\n{100 * ci / ti:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["train (35 flights)", "val (7)", "test (8)"])
    ax.set_ylabel("samples [count]"); ax.legend(loc="upper right"); ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.set_title("Figure 2 - Class distribution per split"); fig.tight_layout(); fig.savefig(f"{FIG}/fig2_class_distribution.png"); plt.close(fig)

    # Fig 3 learning curves
    H = m["hist"]; ep = np.arange(1, len(H["tr_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, H["tr_loss"], label="train"); ax[0].plot(ep, H["va_loss"], label="validation")
    ax[0].axvline(m["best_epoch"], ls="--", c="k", label=f"min val loss (epoch {m['best_epoch']})")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("binary cross-entropy"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(ep, H["tr_acc"], label="train"); ax[1].plot(ep, H["va_acc"], label="validation")
    ax[1].axvline(m["best_epoch"], ls="--", c="k"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend(); ax[1].set_title("Accuracy")
    fig.suptitle("Figure 3 - Learning curves (12 raw features)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig3_learning_curves.png"); plt.close(fig)

    # Fig 4 confusion matrices (baseline and |phi|,|r| extension)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a_, (title, e) in zip(ax, [("Linear, 12 raw features", ev["test"]), ("Extension: + |phi|, |r|", ev2["test"])]):
        cm = np.array(e["cm"]); a_.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2): a_.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
        a_.set_xticks([0, 1]); a_.set_yticks([0, 1]); a_.set_xticklabels(["pred STRAIGHT", "pred TURN"]); a_.set_yticklabels(["true STRAIGHT", "true TURN"])
        a_.set_title(f"{title}\nacc={e['acc']:.3f}")
    fig.suptitle("Figure 4 - Test confusion matrix (GENTLE TURN = 1, threshold 0.5)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig4_confusion.png"); plt.close(fig)

    # Fig 5 ROC
    fig, ax = plt.subplots(figsize=(5, 5))
    for lbl, mm_, ss in [("Linear, 12 raw features", m, sets), ("+ |phi|, |r| (extension)", m2, sets2)]:
        X, y = ss["test"]; f, t_, a = roc(y, predict(mm_["w"], mm_["b"], X)); ax.plot(f, t_, label=f"{lbl} (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "k:", label="chance"); ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
    ax.legend(loc="lower right"); ax.set_title("Figure 5 - Test ROC curve"); fig.tight_layout(); fig.savefig(f"{FIG}/fig5_roc.png"); plt.close(fig)

    # Fig 6 feature distributions
    dtr = df[df.keep]
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for a_, (f, u) in zip(ax.flat[:4], [("phi", "rad"), ("r", "rad/s"), ("vz", "m/s"), ("theta", "rad")]):
        for lab in (0, 1): a_.hist(dtr[dtr.label == lab][f], bins=60, alpha=.6, color=COL[lab], label=NAMES[lab], density=True)
        a_.set_xlabel(f"{f} [{u}]"); a_.set_ylabel("density"); a_.legend(fontsize=7)
    sub = dtr.sample(6000, random_state=0)
    for lab in (0, 1): ax[1, 1].scatter(sub[sub.label == lab].phi, sub[sub.label == lab].r, s=3, alpha=.5, c=COL[lab], label=NAMES[lab])
    ax[1, 1].set_xlabel("roll phi [rad]"); ax[1, 1].set_ylabel("yaw rate r [rad/s]"); ax[1, 1].legend(markerscale=4); ax[1, 1].set_title("phi vs r")
    for lab in (0, 1): ax[1, 2].scatter(sub[sub.label == lab].phi.abs(), sub[sub.label == lab].r.abs(), s=3, alpha=.5, c=COL[lab])
    ax[1, 2].set_xlabel("|phi| [rad]"); ax[1, 2].set_ylabel("|r| [rad/s]"); ax[1, 2].set_title("|phi| vs |r| (extension)")
    fig.suptitle("Figure 6 - Feature distributions by class"); fig.tight_layout(); fig.savefig(f"{FIG}/fig6_features.png"); plt.close(fig)

    # Fig 7 learning curve vs #flights
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, lbl in [("acc", "test accuracy"), ("auc", "test ROC-AUC")]:
        mu_ = [res["learning_curve"][str(s)][key + "_mean"] for s in sizes]; sd_ = [res["learning_curve"][str(s)][key + "_std"] for s in sizes]
        ax.errorbar(sizes, mu_, yerr=sd_, marker="o", capsize=3, label=lbl)
    ax.set_xlabel("training flights [count]"); ax.set_ylabel("score"); ax.legend(); ax.set_xticks(sizes)
    ax.set_title(f"Figure 7 - Learning curve (mean +/- std, {reps} random flight subsets)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig7_flights_learning_curve.png"); plt.close(fig)
    print("DONE")

if __name__ == "__main__":
    main()
