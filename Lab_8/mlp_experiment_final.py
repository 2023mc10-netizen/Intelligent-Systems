"""Part (c): MLP flight-mode recognition (STRAIGHT vs GENTLE TURN) + comparison with Parts (a) and (b).

Same data, same flight-level split (35/7/8), same train-only scaler as experiment.py / svm_experiment.py.
The MLP (forward pass, back-propagation, Adam, early stopping) is written in NumPy, like Part (a).

Run:   python mlp_experiment.py            (full run, ~10-20 min on one CPU)
       python mlp_experiment.py --quick    (smoke test: short training, few repetitions)

Needs experiment.py, svm_experiment.py, sim.py in the same folder. If results.json / svm_results.json
(written by those two scripts) are missing they are generated first.

Outputs (next to this file):
    figures_mlp/   all figures      mlp_results.json   all numbers      mlp_results_table.csv   Section 5.3 table
    mlp_<k>hidden.npz              weights + scaler of each MLP

Figures
    Manual   : fig1 learning curves | fig2 validation comparison | fig3 test confusion matrices
               fig4 test metrics    | fig5 MLP probability slice in (phi, r)
    Boundary : decB1 slice of every model (other 10 inputs at their training mean)
               decB2 every technique re-trained on (phi, r) ONLY, so data and boundary live in the same plane
    Compare  : cmpA epoch curves | cmpB ROC | cmpC accuracy per split | cmpD learning curve vs #flights
               cmpE measurement-noise sweep | cmpF per-flight bias | cmpG seed robustness of the MLPs
               cmpH neurons-per-layer sweep (depth fixed at 1, 2, 3 hidden layers)  [also: --sweep-only]
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.svm import SVC, LinearSVC

import experiment as E            # Part (a) logistic regression
import svm_experiment as S        # Part (b) SVM
from experiment import (generate, split_flights, make_sets, metrics, roc, add_abs, sigmoid, bce_logits,
                        STATE, NAMES, COL, SIM_SEED, SPLIT_SEED, INIT_SEED)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
ap.add_argument("--sweep-only", action="store_true", help="run only the neurons-per-layer sweep (cmpH)")
ap.add_argument("--width", type=int, default=16, help="neurons per hidden layer (handout: 16)"); ARGS = ap.parse_args()

OUT = os.path.dirname(os.path.abspath(__file__))
SUF = "" if ARGS.width == 16 else f"_w{ARGS.width}"          # non-default widths get their own output files
FIG = os.path.join(OUT, "figures_mlp" + SUF); os.makedirs(FIG, exist_ok=True)
HP = dict(width=ARGS.width, lr=1e-3, bs=64, max_ep=300, lam=1e-4, patience=20)     # Section 4.2 of the handout
N_SEEDS, LC_SIZES, LC_REPS, NOISE_LEVELS = 5, [7, 14, 21, 28, 35], 8, [0, 1, 2, 4, 8]
SWEEP_WIDTHS, SWEEP_DEPTHS = [1, 2, 4, 8, 16, 32, 64], [1, 2, 3]       # fixed depths, varying neurons per hidden layer
if ARGS.quick:
    HP.update(max_ep=40); N_SEEDS, LC_SIZES, LC_REPS, NOISE_LEVELS = 2, [7, 35], 2, [0, 4]
    SWEEP_WIDTHS = [1, 4, 16]

# ---------------------------------------------------------------- model registry
ORDER = ["LR", "SVM-lin", "SVM-rbf", "MLP0", "MLP1", "MLP2", "MLP3", "LR+abs"]
LABEL = {"LR": "Logistic reg. (a)", "SVM-lin": "Linear SVM (b)", "SVM-rbf": "RBF-SVM (nonlinear)",
         "MLP0": "MLP 0 (no hidden)", "MLP1": "MLP 1 (1 hidden)", "MLP2": "MLP 2 (2 hidden)",
         "MLP3": "MLP 3 (3 hidden)", "LR+abs": "LR + |phi|,|r| (ext.)"}
MCOL = {"LR": "tab:blue", "SVM-lin": "tab:cyan", "SVM-rbf": "tab:purple", "MLP0": "tab:olive", "MLP1": "tab:red",
        "MLP2": "tab:orange", "MLP3": "tab:brown", "LR+abs": "tab:green"}
MLPS = ["MLP0", "MLP1", "MLP2", "MLP3"]
nhid = lambda key: int(key[3:])
LEG = [Line2D([], [], marker="o", ls="", mfc=COL[l], mec="k", label=f"{NAMES[l]} (test samples)") for l in (0, 1)] + [Line2D([], [], c="k", lw=1.6, label="decision boundary")]


# ---------------------------------------------------------------- MLP (NumPy)
class MLP:
    """n_in -> [width ReLU]*L -> 1 logit. Init = PyTorch nn.Linear default, U(-1/sqrt(fan_in), +1/sqrt(fan_in))."""
    def __init__(self, n_in, hidden, rng):
        sizes = [n_in, *hidden, 1]; self.W, self.b = [], []
        for a, c in zip(sizes[:-1], sizes[1:]):
            lim = 1 / np.sqrt(a)
            self.W.append(rng.uniform(-lim, lim, (a, c))); self.b.append(rng.uniform(-lim, lim, c))

    def forward(self, X, cache=False):
        A, Z = [X], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z.append(A[-1] @ W + b)
            if i < len(self.W) - 1: A.append(np.maximum(Z[-1], 0.0))       # ReLU
        return (Z[-1][:, 0], A, Z) if cache else Z[-1][:, 0]

    def grads(self, X, y, lam):
        z, A, Z = self.forward(X, True)
        d = ((sigmoid(z) - y) / len(y))[:, None]                           # dBCE/dlogit (mean over batch)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = A[i].T @ d + lam * self.W[i]                           # L2 on weights only (as in Part a)
            gb[i] = d.sum(0)
            if i: d = (d @ self.W[i].T) * (Z[i - 1] > 0)                   # back through ReLU
        return gW, gb

    def params(self): return self.W + self.b
    def snapshot(self): return [p.copy() for p in self.params()]
    def restore(self, snap):
        for p, q in zip(self.params(), snap): p[...] = q


def train_mlp(Xtr, ytr, Xva, yva, hidden, seed=INIT_SEED, lr=None, bs=None, max_ep=None, lam=None, patience=None):
    lr, bs, max_ep, lam, patience = [HP[k] if v is None else v for k, v in
                                     zip(["lr", "bs", "max_ep", "lam", "patience"], [lr, bs, max_ep, lam, patience])]
    rng = np.random.default_rng(seed); net = MLP(Xtr.shape[1], hidden, rng); P = net.params()
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0; b1, b2, eps = 0.9, 0.999, 1e-8
    H = {k: [] for k in ["tr_loss", "va_loss", "tr_acc", "va_acc"]}
    best, snap, bep, wait, reason, n = np.inf, net.snapshot(), 0, 0, "max epochs reached", len(ytr)
    for ep in range(1, max_ep + 1):
        perm = rng.permutation(n)                                          # shuffle rows every epoch
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; gW, gb = net.grads(Xtr[idx], ytr[idx], lam); t += 1
            c1, c2 = 1 - b1 ** t, 1 - b2 ** t
            for p, g, mm, vv in zip(P, gW + gb, m, v):                     # Adam
                mm *= b1; mm += (1 - b1) * g; vv *= b2; vv += (1 - b2) * g * g
                p -= lr * (mm / c1) / (np.sqrt(vv / c2) + eps)
        ztr, zva = net.forward(Xtr), net.forward(Xva)
        H["tr_loss"].append(bce_logits(ztr, ytr)); H["va_loss"].append(bce_logits(zva, yva))
        H["tr_acc"].append(float(np.mean((ztr >= 0) == ytr))); H["va_acc"].append(float(np.mean((zva >= 0) == yva)))
        if H["va_loss"][-1] < best - 1e-9: best, snap, bep, wait = H["va_loss"][-1], net.snapshot(), ep, 0
        else:
            wait += 1
            if wait >= patience: reason = f"early stopping (no val-loss improvement for {patience} epochs)"; break
    net.restore(snap)                                                      # restore best-validation-loss weights
    return dict(net=net, best_epoch=bep, epochs_run=ep, reason=reason, hist=H, best_val_loss=float(best),
                hidden=list(hidden), seed=seed)


def gradcheck():
    """Finite-difference check of the hand-written back-propagation (2 hidden layers, L2 term included)."""
    rng = np.random.default_rng(0); X = rng.normal(size=(24, 5)); y = (rng.random(24) > .5).astype(float)
    net = MLP(5, (4, 3), rng); lam = 1e-3
    loss = lambda: bce_logits(net.forward(X), y) + 0.5 * lam * sum((W ** 2).sum() for W in net.W)
    gW, gb = net.grads(X, y, lam); worst = 0.0
    for p, g in zip(net.params(), gW + gb):
        for ix in np.ndindex(*p.shape):
            o = p[ix]; p[ix] = o + 1e-6; lp = loss(); p[ix] = o - 1e-6; lm = loss(); p[ix] = o
            num = (lp - lm) / 2e-6; worst = max(worst, abs(num - g[ix]) / max(1e-8, abs(num) + abs(g[ix])))
    return worst


# ---------------------------------------------------------------- generic fit helpers
def fit_score(key, s, seed, hp):
    """Train technique `key` on standardized sets s -> function(X_std) -> real score (decision threshold = 0)."""
    Xtr, ytr = s["train"]
    if key in ("LR", "LR+abs"):
        m = E.train(*s["train"], *s["val"], seed=seed); return lambda X, w=m["w"], b=m["b"]: X @ w + b
    if key == "SVM-lin":
        return LinearSVC(C=hp["C_lin"], max_iter=20000, random_state=INIT_SEED).fit(Xtr, ytr).decision_function
    if key == "SVM-rbf":
        return SVC(C=hp["C_rbf"], gamma=hp["g_rbf"], kernel="rbf", cache_size=1500).fit(Xtr, ytr).decision_function
    r = train_mlp(*s["train"], *s["val"], hidden=(HP["width"],) * nhid(key), seed=seed)
    return r["net"].forward


def ev_scores(sets, f):
    out, Z = {}, {}
    for k, (X, y) in sets.items():
        z = f(X); r = metrics(y, (z >= 0).astype(float)); r["auc"] = roc(y, z)[2]; r["n"] = int(len(y))
        r["counts"] = [int((y == 0).sum()), int((y == 1).sum())]; out[k] = r; Z[k] = z
    return out, Z


def macro_f1(r): return 0.5 * (r["straight"][2] + r["turn"][2])


def ensure_baselines():
    if not os.path.exists(os.path.join(OUT, "results.json")): E.main()
    if not os.path.exists(os.path.join(OUT, "svm_results.json")): S.main()
    return json.load(open(os.path.join(OUT, "results.json"))), json.load(open(os.path.join(OUT, "svm_results.json")))


def style_cm(ax, cm, title):
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["pred S", "pred T"]); ax.set_yticklabels(["true S", "true T"])
    ax.set_title(title, fontsize=8)


def n_params(n_in, hidden):
    sz = [n_in, *hidden, 1]; return int(sum(a * c + c for a, c in zip(sz[:-1], sz[1:])))


def width_sweep(sets, T0):
    """Keep the number of hidden layers fixed (1, 2, 3) and change the neurons per hidden layer.
    Every (depth, width) is trained from scratch with N_SEEDS random initialisations; same split/scaler/settings."""
    y = sets["test"][1]; raw, rows = {}, []
    for d in SWEEP_DEPTHS:
        for w in SWEEP_WIDTHS:
            rs = []
            for sd_ in range(INIT_SEED, INIT_SEED + N_SEEDS):
                r = train_mlp(*sets["train"], *sets["val"], hidden=(w,) * d, seed=sd_); z = r["net"].forward(sets["test"][0])
                rs.append(dict(seed=sd_, val_loss=r["best_val_loss"], test_acc=metrics(y, (z >= 0).astype(float))["acc"], test_auc=roc(y, z)[2], epoch=r["best_epoch"]))
            raw[f"{d}x{w}"] = rs; g = lambda k: np.array([q[k] for q in rs])
            rows.append(dict(hidden_layers=d, neurons_per_layer=w, parameters=n_params(len(STATE), (w,) * d),
                             val_loss_mean=g("val_loss").mean(), val_loss_std=g("val_loss").std(),
                             test_acc_mean=g("test_acc").mean(), test_acc_std=g("test_acc").std(), test_acc_min=g("test_acc").min(), test_acc_max=g("test_acc").max(),
                             test_auc_mean=g("test_auc").mean(), best_epoch_mean=g("epoch").mean()))
            q = rows[-1]; print(f"[{time.time()-T0:5.0f}s] sweep {d} hidden x {w:>2} neurons ({q['parameters']:>5} params): val BCE {q['val_loss_mean']:.4f} | test acc {q['test_acc_mean']:.3f} (min {q['test_acc_min']:.3f}, max {q['test_acc_max']:.3f})")
    T = pd.DataFrame(rows); T.round(5).to_csv(os.path.join(OUT, "mlp_width_sweep.csv"), index=False)
    print("\n=== NEURONS-PER-LAYER SWEEP (mean over %d seeds) ===\n" % N_SEEDS, T.round(4).to_string(index=False))
    for d in SWEEP_DEPTHS:                                                   # selection uses VALIDATION loss only
        sub = T[T.hidden_layers == d]; b = sub.loc[sub.val_loss_mean.idxmin()]
        print(f"  {d} hidden layer(s): lowest mean validation BCE at {int(b.neurons_per_layer)} neurons/layer ({b.val_loss_mean:.4f})")

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2)); cm_ = {1: "tab:red", 2: "tab:orange", 3: "tab:brown"}
    for d in SWEEP_DEPTHS:
        sub = T[T.hidden_layers == d]; xs = sub.neurons_per_layer.to_numpy(); c = cm_[d]; lab = f"{d} hidden layer" + ("s" if d > 1 else "")
        ax[0, 0].errorbar(xs, sub.val_loss_mean, yerr=sub.val_loss_std, marker="o", capsize=3, c=c, label=lab)
        ax[0, 1].errorbar(xs, sub.test_acc_mean, yerr=sub.test_acc_std, marker="o", capsize=3, c=c, label=lab)
        ax[1, 0].errorbar(xs, sub.test_auc_mean, marker="o", c=c, label=lab)
        ax[1, 1].plot(sub.parameters, sub.test_acc_mean, marker="o", c=c, label=lab)
        for w in SWEEP_WIDTHS:
            v = [q["test_acc"] for q in raw[f"{d}x{w}"]]; ax[0, 1].scatter([w] * len(v), v, s=8, c=c, alpha=.35)
    for a_, t_ in zip(ax.flat, ["best validation BCE (mean +/- std over seeds)", "test accuracy (mean +/- std; dots = individual seeds)", "test ROC-AUC (mean)", "test accuracy (mean) vs trainable parameters"]):
        a_.set_ylabel(t_.split(" (")[0]); a_.set_title(t_, fontsize=9); a_.set_xscale("log", base=2 if a_ is not ax[1, 1] else 10); a_.legend(fontsize=8)
        a_.set_xlabel("neurons per hidden layer" if a_ is not ax[1, 1] else "trainable parameters")
        if a_ is not ax[1, 1]: a_.set_xticks(SWEEP_WIDTHS); a_.set_xticklabels(SWEEP_WIDTHS)
    ax[0, 0].set_yscale("log"); ax[0, 1].axhline(.5, c="gray", ls=":")
    fig.suptitle(f"Comparison H - Neurons-per-layer sweep with the number of hidden layers fixed ({N_SEEDS} seeds per point)"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpH_width_sweep.png"); plt.close(fig)
    json.dump(dict(rows=rows, per_seed=raw), open(os.path.join(OUT, "mlp_width_sweep.json"), "w"), indent=1, default=lambda o: float(o))
    return dict(rows=rows, per_seed=raw)


# ====================================================================== MAIN
def main():
    T0 = time.time(); R = {}
    print(f"hidden-layer width = {HP['width']} neurons")
    res_lr, res_svm = ensure_baselines()
    print(f"[{time.time()-T0:5.0f}s] baselines available")

    # ---- 0. data, split, disjointness check, back-prop check ----------------
    df = generate(SIM_SEED); dfa = add_abs(df); split = split_flights(df)
    ids = [set(v) for v in split.values()]
    disjoint = not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert disjoint and split == {k: sorted(v) for k, v in res_lr["split"].items()}, "split differs from Part (a)"
    print("flights disjoint:", disjoint, {k: len(v) for k, v in split.items()}, "| same split as Part (a): True")
    ge = gradcheck(); print(f"back-prop finite-difference check: max relative error {ge:.2e}"); assert ge < 1e-5
    R["setup"] = dict(seeds=dict(sim=SIM_SEED, split=SPLIT_SEED, init=INIT_SEED), hp=HP, split=split,
                      flights_disjoint=disjoint, backprop_check=ge, optimizer="Adam (hand-written)", activation="ReLU",
                      loss="binary cross-entropy on logits", scaler="mean/std from TRAIN rows only")

    sets, mu, sd = make_sets(df, split, STATE, np.random.default_rng(SPLIT_SEED + 1))    # identical to Parts (a), (b)
    F2 = STATE + ["abs_phi", "abs_r"]
    sets_abs, mu_abs, sd_abs = make_sets(dfa, split, F2, np.random.default_rng(SPLIT_SEED + 1))
    if ARGS.sweep_only:
        plt.rcParams.update({"figure.dpi": 130, "font.size": 9}); width_sweep(sets, T0); print(f"\nDONE in {time.time()-T0:.0f}s  ->  {FIG}"); return
    hp = dict(C_lin=res_svm["variants"]["linear SVM, 12 features"]["C"], C_rbf=res_svm["rbf12"]["C"], g_rbf=res_svm["rbf12"]["gamma"])
    R["setup"]["svm_hyperparameters_from_part_b"] = hp

    # ---- 1. every technique on the 12 state features ------------------------
    M = {}                                   # key -> dict(f, sets, feats, mu, sd, label, info)
    for key in ["LR", "SVM-lin", "SVM-rbf"]:
        f = fit_score(key, sets, INIT_SEED, hp); M[key] = dict(f=f, sets=sets, feats=STATE, mu=mu, sd=sd)
    M["LR+abs"] = dict(f=fit_score("LR+abs", sets_abs, INIT_SEED, hp), sets=sets_abs, feats=F2, mu=mu_abs, sd=sd_abs)
    print(f"[{time.time()-T0:5.0f}s] baselines re-fitted")

    runs = {}
    for key in MLPS:
        r = train_mlp(*sets["train"], *sets["val"], hidden=(HP["width"],) * nhid(key), seed=INIT_SEED); runs[key] = r
        M[key] = dict(f=r["net"].forward, sets=sets, feats=STATE, mu=mu, sd=sd, info=r)
        print(f"[{time.time()-T0:5.0f}s] {key}: best epoch {r['best_epoch']}/{r['epochs_run']} | best val BCE {r['best_val_loss']:.4f} | {r['reason']}")
        net = r["net"]; np.savez(os.path.join(OUT, f"mlp_{nhid(key)}hidden{SUF}.npz"), mu=mu, sd=sd, n_hidden=nhid(key),
                                 **{f"W{i}": W for i, W in enumerate(net.W)}, **{f"b{i}": b for i, b in enumerate(net.b)})

    EV, Z = {}, {}
    for key in ORDER: EV[key], Z[key] = ev_scores(M[key]["sets"], M[key]["f"])

    # sanity: re-fitted baselines must reproduce the saved Part (a)/(b) numbers
    chk = [("LR", EV["LR"]["test"]["acc"], res_lr["eval"]["test"]["acc"]),
           ("SVM-lin", EV["SVM-lin"]["test"]["acc"], res_svm["variants"]["linear SVM, 12 features"]["acc"]),
           ("SVM-rbf", EV["SVM-rbf"]["test"]["acc"], res_svm["rbf12"]["eval"]["test"]["acc"]),
           ("LR+abs", EV["LR+abs"]["test"]["acc"], res_lr["ext_abs"]["eval"]["test"]["acc"])]
    for k, a, b in chk: print(f"  reproduces saved {k:8s} test acc: {a:.4f} vs {b:.4f}  {'OK' if abs(a-b) < 1e-3 else 'MISMATCH'}")
    R["baseline_reproduction"] = {k: dict(refit=a, saved=b) for k, a, b in chk}

    # ---- 2. model selection on VALIDATION loss only (test untouched for this) --
    sel = min(MLPS, key=lambda k: runs[k]["best_val_loss"])
    print("MLP depth selected by validation BCE:", sel, {k: round(runs[k]["best_val_loss"], 4) for k in MLPS})
    R["selected_mlp_by_val_loss"] = sel

    # ---- 3. combined results table (Section 5.3) ------------------------------
    rows = [("Test accuracy", lambda e: e["acc"]),
            ("STRAIGHT precision", lambda e: e["straight"][0]), ("STRAIGHT recall", lambda e: e["straight"][1]), ("STRAIGHT F1", lambda e: e["straight"][2]),
            ("GENTLE TURN precision", lambda e: e["turn"][0]), ("GENTLE TURN recall", lambda e: e["turn"][1]), ("GENTLE TURN F1", lambda e: e["turn"][2]),
            ("Test ROC-AUC", lambda e: e["auc"]), ("Val accuracy", None), ("Val ROC-AUC", None)]
    tab = pd.DataFrame({LABEL[k]: [(fn(EV[k]["test"]) if fn else (EV[k]["val"]["acc"] if "accuracy" in nm else EV[k]["val"]["auc"]))
                                   for nm, fn in rows] for k in ORDER}, index=[nm for nm, _ in rows])
    tab.round(4).to_csv(os.path.join(OUT, f"mlp_results_table{SUF}.csv"))
    print("\n=== COMBINED RESULTS TABLE (Section 5.3) ===\n", tab.round(3).to_string(), "\n")
    print("Test confusion matrices [[TN FP],[FN TP]] (GENTLE TURN = 1):")
    for k in ORDER: print(f"  {LABEL[k]:24s}", EV[k]["test"]["cm"])
    R["eval"] = EV
    R["mlp_runs"] = {k: {a: runs[k][a] for a in ["best_epoch", "epochs_run", "reason", "best_val_loss", "hidden", "seed"]} for k in MLPS}

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    # ---------------- Fig 1: MLP learning curves
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for a_, key in zip(ax.flat, MLPS):
        H, r = runs[key]["hist"], runs[key]; ep = np.arange(1, len(H["tr_loss"]) + 1)
        a_.plot(ep, H["tr_loss"], label="train"); a_.plot(ep, H["va_loss"], label="validation")
        a_.axvline(r["best_epoch"], ls="--", c="k", lw=1); a_.plot(r["best_epoch"], r["best_val_loss"], "k*", ms=11, label=f"best val loss (epoch {r['best_epoch']})")
        a_.set_xlabel("epoch"); a_.set_ylabel("binary cross-entropy"); a_.legend(fontsize=7)
        a_.set_title(f"{LABEL[key]}  [{r['epochs_run']} epochs run]", fontsize=9)
    fig.suptitle("Figure 1 (MLP) - Learning curves: train vs validation BCE for each depth"); fig.tight_layout(); fig.savefig(f"{FIG}/fig1_learning_curves.png"); plt.close(fig)

    # ---------------- Fig 2: validation comparison
    fig, ax = plt.subplots(figsize=(11, 4.2)); w = 0.26; x = np.arange(len(ORDER))
    for j, (nm, fn) in enumerate([("accuracy", lambda e: e["acc"]), ("macro F1", macro_f1), ("ROC-AUC", lambda e: e["auc"])]):
        vals = [fn(EV[k]["val"]) for k in ORDER]; b_ = ax.bar(x + (j - 1) * w, vals, w, label=nm)
        for rect, v_ in zip(b_, vals): ax.text(rect.get_x() + w / 2, v_ + .01, f"{v_:.2f}", ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[k] for k in ORDER], rotation=20, ha="right"); ax.set_ylim(0, 1.15); ax.axhline(.5, c="gray", ls=":", lw=1)
    ax.legend(ncol=3, loc="upper left"); ax.set_title(f"Figure 2 (MLP) - Validation comparison (MLP depth chosen by validation loss: {LABEL[sel]})")
    fig.tight_layout(); fig.savefig(f"{FIG}/fig2_validation_comparison.png"); plt.close(fig)

    # ---------------- Fig 3: confusion matrices
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.4))
    for a_, key in zip(ax.flat, ORDER):
        e = EV[key]["test"]; style_cm(a_, np.array(e["cm"]), f"{LABEL[key]}\nacc={e['acc']:.3f}  AUC={e['auc']:.3f}")
    fig.suptitle("Figure 3 (MLP) - Test confusion matrices (rows = true, cols = predicted; S = STRAIGHT = 0, T = GENTLE TURN = 1)"); fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_confusion_matrices.png"); plt.close(fig)

    # ---------------- Fig 4: test metrics heat-table + bars
    cols = ["acc", "S prec", "S rec", "S F1", "T prec", "T rec", "T F1", "AUC"]
    Mx = np.array([[EV[k]["test"]["acc"], *EV[k]["test"]["straight"], *EV[k]["test"]["turn"], EV[k]["test"]["auc"]] for k in ORDER])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    im = ax[0].imshow(Mx, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]): ax[0].text(j, i, f"{Mx[i, j]:.3f}", ha="center", va="center", fontsize=8)
    ax[0].set_xticks(range(len(cols))); ax[0].set_xticklabels(cols); ax[0].set_yticks(range(len(ORDER))); ax[0].set_yticklabels([LABEL[k] for k in ORDER])
    ax[0].set_title("All test metrics (S = STRAIGHT, T = GENTLE TURN)"); plt.colorbar(im, ax=ax[0], fraction=.03)
    x = np.arange(3)
    for i, k in enumerate(ORDER):
        ax[1].bar(x + (i - 3.5) * .1, [EV[k]["test"]["acc"], macro_f1(EV[k]["test"]), EV[k]["test"]["auc"]], .1, color=MCOL[k], label=LABEL[k])
    ax[1].set_xticks(x); ax[1].set_xticklabels(["accuracy", "macro F1", "ROC-AUC"]); ax[1].axhline(.5, c="gray", ls=":"); ax[1].set_ylim(0, 1.05)
    ax[1].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.1)); ax[1].set_title("Headline test metrics")
    fig.suptitle("Figure 4 (MLP) - Test metrics (rule: p >= 0.5 for LR/MLP, score >= 0 for SVM)"); fig.tight_layout(); fig.savefig(f"{FIG}/fig4_test_metrics.png"); plt.close(fig)

    # ---------------- shared geometry for the (phi, r) slice
    dk = df[df.keep]; PL, RL = 1.1 * dk.phi.abs().max(), 1.1 * dk.r.abs().max()
    NG = 120 if ARGS.quick else 160
    pg, rg = np.meshgrid(np.linspace(-PL, PL, NG), np.linspace(-RL, RL, NG))
    dte = dk[dk.flight_id.isin(split["test"])]; dte = dte.sample(min(2500, len(dte)), random_state=0)

    def slice_score(b):
        """Vary phi and r; every other standardized input held at 0 (= its training mean); |phi|,|r| follow phi, r."""
        Xr = np.tile(b["mu"], (pg.size, 1)); i = {f: b["feats"].index(f) for f in b["feats"]}
        Xr[:, i["phi"]], Xr[:, i["r"]] = pg.ravel(), rg.ravel()
        if "abs_phi" in i: Xr[:, i["abs_phi"]], Xr[:, i["abs_r"]] = np.abs(pg.ravel()), np.abs(rg.ravel())
        return b["f"]((Xr - b["mu"]) / b["sd"]).reshape(pg.shape)

    def boundary_panel(a_, Zg, title, prob=False):
        if prob:
            pc = a_.pcolormesh(pg, rg, sigmoid(Zg), cmap="coolwarm", vmin=0, vmax=1, shading="auto")
        else:
            a_.contourf(pg, rg, (Zg >= 0).astype(float), levels=[-.5, .5, 1.5], colors=["#cfe0ff", "#ffd0d0"]); pc = None
        if Zg.min() < 0 < Zg.max(): a_.contour(pg, rg, Zg, levels=[0], colors="k", linewidths=1.6)
        for lab in (0, 1):
            q = dte[dte.label == lab]; a_.scatter(q.phi, q.r, s=14, c=COL[lab], edgecolors="k", linewidths=.4, alpha=.9)
        a_.set_xlim(-PL, PL); a_.set_ylim(-RL, RL); a_.set_xlabel("roll phi [rad]"); a_.set_ylabel("yaw rate r [rad/s]"); a_.set_title(title, fontsize=8)
        return pc

    # ---------------- Fig 5: MLP probability slice (manual's optional figure)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.8), constrained_layout=True); pc = None
    for a_, key in zip(ax, MLPS):
        pc = boundary_panel(a_, slice_score(M[key]), f"{LABEL[key]}\nP(GENTLE TURN) slice, test acc {EV[key]['test']['acc']:.3f}", prob=True)
    fig.colorbar(pc, ax=ax, fraction=.015, label="P(GENTLE TURN | x)")
    fig.suptitle("Figure 5 (MLP) - Decision-region slice: phi and r varied, other ten standardized inputs = 0\n(black line: P = 0.5; dots: test samples, red = GENTLE TURN, blue = STRAIGHT)")
    fig.savefig(f"{FIG}/fig5_decision_slice_mlp.png"); plt.close(fig)

    # ---------------- decB1: slice of EVERY technique
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.2))
    for a_, key in zip(ax.flat, ORDER):
        boundary_panel(a_, slice_score(M[key]), f"{LABEL[key]}\ntest acc {EV[key]['test']['acc']:.3f}  AUC {EV[key]['test']['auc']:.3f}")
    fig.suptitle("Decision boundaries B1 - every technique, 12-feature models sliced in the (phi, r) plane (other inputs at training mean; black line = decision boundary)")
    fig.tight_layout(rect=(0, .05, 1, .96)); fig.legend(handles=LEG, loc="lower center", ncol=3); fig.savefig(f"{FIG}/decB1_boundaries_all_models_slice.png"); plt.close(fig)
    print(f"[{time.time()-T0:5.0f}s] figures 1-5 + slice boundaries done")

    # ---------------- decB2: every technique trained on (phi, r) ONLY
    s2, mu2, sd2 = make_sets(df, split, ["phi", "r"], np.random.default_rng(SPLIT_SEED + 1))
    hp2 = dict(C_lin=res_svm["variants"]["linear SVM, 12 features"]["C"], C_rbf=res_svm["variants"]["RBF, phi & r only"]["C"], g_rbf=res_svm["variants"]["RBF, phi & r only"]["gamma"])
    keys2 = ["LR", "SVM-lin", "SVM-rbf", "MLP0", "MLP1", "MLP2", "MLP3"]
    grid2 = ((np.c_[pg.ravel(), rg.ravel()] - mu2) / sd2); acc2 = {}
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.2))
    for a_, key in zip(ax.flat, keys2):
        f = fit_score(key, s2, INIT_SEED, hp2); e, _ = ev_scores(s2, f); acc2[key] = dict(acc=e["test"]["acc"], auc=e["test"]["auc"])
        boundary_panel(a_, f(grid2).reshape(pg.shape), f"{LABEL[key]} trained on (phi, r) only\ntest acc {e['test']['acc']:.3f}  AUC {e['test']['auc']:.3f}")
    ax.flat[-1].axis("off"); ax.flat[-1].legend(handles=LEG, loc="center", fontsize=10)
    fig.suptitle("Decision boundaries B2 - every technique re-trained on (phi, r) only: the data and the boundary share the same plane")
    fig.tight_layout(); fig.savefig(f"{FIG}/decB2_boundaries_phi_r_only.png"); plt.close(fig)
    R["phi_r_only_models"] = acc2; print("(phi, r)-only test accuracy:", {k: round(v["acc"], 3) for k, v in acc2.items()})
    print(f"[{time.time()-T0:5.0f}s] decB2 done")

    # ---------------- cmpA: epoch curves LR vs MLPs
    lr_m = E.train(*sets["train"], *sets["val"]); H0 = lr_m["hist"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    series = [("LR", H0)] + [(k, runs[k]["hist"]) for k in MLPS]
    for key, H in series:
        ep = np.arange(1, len(H["va_loss"]) + 1)
        ax[0].plot(ep, H["va_loss"], c=MCOL[key], label=LABEL[key]); ax[1].plot(ep, H["tr_loss"], c=MCOL[key], label=LABEL[key]); ax[2].plot(ep, H["va_acc"], c=MCOL[key], label=LABEL[key])
    for a_, t_ in zip(ax, ["validation BCE", "training BCE", "validation accuracy"]): a_.set_xlabel("epoch"); a_.set_ylabel(t_); a_.set_title(t_); a_.legend(fontsize=7)
    fig.suptitle("Comparison A - Learning curves of logistic regression (Part a) vs the four MLPs (SVMs have no epochs: dual solver)"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpA_epoch_curves.png"); plt.close(fig)

    # ---------------- cmpB: ROC of all techniques
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for a_, zoom in zip(ax, [False, True]):
        for key in ORDER:
            fp, tp, au = roc(M[key]["sets"]["test"][1], Z[key]["test"]); a_.plot(fp, tp, c=MCOL[key], lw=1.6, ls="--" if key in ("LR", "SVM-lin") else "-", label=f"{LABEL[key]} (AUC={au:.3f})")
        a_.plot([0, 1], [0, 1], "k:", label="chance"); a_.set_xlabel("false-positive rate"); a_.set_ylabel("true-positive rate")
        if zoom: a_.set_xlim(0, .25); a_.set_ylim(.75, 1.01); a_.set_title("zoom: low false-positive region")
        else: a_.legend(loc="lower right", fontsize=7); a_.set_title("full ROC")
    fig.suptitle("Comparison B - Test ROC curves, all techniques (score = logit for LR/MLP, decision_function for SVMs)"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpB_roc_all.png"); plt.close(fig)

    # ---------------- cmpC: accuracy on train / val / test
    fig, ax = plt.subplots(figsize=(11, 4.2)); w = .26; x = np.arange(len(ORDER))
    for j, sp in enumerate(["train", "val", "test"]):
        ax.bar(x + (j - 1) * w, [EV[k][sp]["acc"] for k in ORDER], w, label=sp)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[k] for k in ORDER], rotation=20, ha="right"); ax.axhline(.5, c="gray", ls=":"); ax.set_ylim(0, 1.05); ax.legend(ncol=3)
    ax.set_ylabel("accuracy"); ax.set_title("Comparison C - Accuracy on train / validation / test (a large train-to-test gap = overfitting)")
    fig.tight_layout(); fig.savefig(f"{FIG}/cmpC_accuracy_by_split.png"); plt.close(fig)

    # ---------------- cmpD: learning curve vs number of training flights (same subsets as Parts a, b)
    LC = {"LR": {int(s): v for s, v in res_lr["learning_curve"].items()}, "SVM-rbf": {int(s): v for s, v in res_svm["learning_curve"].items()}}
    for key in ["SVM-lin", "MLP1", "MLP2"]:
        LC[key] = {}
        for s_ in LC_SIZES:
            v = []
            for r_ in range(LC_REPS):
                rr = np.random.default_rng(1000 * s_ + r_)
                sub = sorted(rr.choice(split["train"], s_, replace=False)) if s_ < 35 else split["train"]
                sb, _, _ = make_sets(df, dict(train=sub, val=split["val"], test=split["test"]), STATE, np.random.default_rng(r_))
                z = fit_score(key, sb, r_, hp)(sb["test"][0]); y = sb["test"][1]; v.append((metrics(y, (z >= 0).astype(float))["acc"], roc(y, z)[2]))
            a = np.array(v); LC[key][s_] = dict(acc_mean=float(a[:, 0].mean()), acc_std=float(a[:, 0].std()), auc_mean=float(a[:, 1].mean()), auc_std=float(a[:, 1].std()))
        print(f"[{time.time()-T0:5.0f}s] learning curve {key}: " + " ".join(f"{s}:{LC[key][s]['acc_mean']:.3f}" for s in LC_SIZES))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for key in ["LR", "SVM-lin", "SVM-rbf", "MLP1", "MLP2"]:
        sz = [s for s in LC_SIZES if s in LC[key]]
        for a_, m_ in zip(ax, ["acc", "auc"]):
            a_.errorbar(sz, [LC[key][s][m_ + "_mean"] for s in sz], yerr=[LC[key][s][m_ + "_std"] for s in sz], marker="o", capsize=3, c=MCOL[key], label=LABEL[key])
    for a_, t_ in zip(ax, ["test accuracy", "test ROC-AUC"]): a_.set_xlabel("training flights [count]"); a_.set_ylabel(t_); a_.axhline(.5, c="gray", ls=":"); a_.set_xticks(LC_SIZES); a_.legend(fontsize=7)
    fig.suptitle(f"Comparison D - Learning curve vs number of training flights (mean +/- std over {LC_REPS} random flight subsets)"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpD_learning_curve_flights.png"); plt.close(fig); R["learning_curve"] = {k: {str(s): v for s, v in d.items()} for k, d in LC.items()}

    # ---------------- cmpE: measurement-noise sweep
    NZ = {"LR": [dict(noise_level=r["noise_level"], **r["linear"]) for r in res_lr["noise"]],
          "LR+abs": [dict(noise_level=r["noise_level"], **r["with_abs"]) for r in res_lr["noise"]],
          "SVM-rbf": res_svm["noise"]}
    for key in ["SVM-lin", "MLP1", "MLP2"]:
        NZ[key] = []
        for lvl in NOISE_LEVELS:
            s_, _, _ = make_sets(generate(SIM_SEED, noise_level=lvl), split, STATE, np.random.default_rng(SPLIT_SEED + 1))
            z = fit_score(key, s_, INIT_SEED, hp)(s_["test"][0]); y = s_["test"][1]
            NZ[key].append(dict(noise_level=lvl, acc=metrics(y, (z >= 0).astype(float))["acc"], auc=roc(y, z)[2]))
        print(f"[{time.time()-T0:5.0f}s] noise sweep {key}: " + " ".join(f"{r['noise_level']}:{r['acc']:.3f}" for r in NZ[key]))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for key in ["LR", "LR+abs", "SVM-lin", "SVM-rbf", "MLP1", "MLP2"]:
        lv = [r["noise_level"] for r in NZ[key]]
        for a_, m_ in zip(ax, ["acc", "auc"]): a_.plot(range(len(lv)), [r[m_] for r in NZ[key]], "o-", c=MCOL[key], label=LABEL[key])
        ax[0].set_xticks(range(len(lv))); ax[0].set_xticklabels(lv); ax[1].set_xticks(range(len(lv))); ax[1].set_xticklabels(lv)
    for a_, t_ in zip(ax, ["test accuracy", "test ROC-AUC"]): a_.set_xlabel("measurement-noise level (x sim.CFG['noise'])"); a_.set_ylabel(t_); a_.axhline(.5, c="gray", ls=":"); a_.legend(fontsize=7)
    fig.suptitle("Comparison E - Robustness to measurement noise (hyper-parameters fixed, noise added to all splits)"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpE_noise_sweep.png"); plt.close(fig); R["noise"] = NZ

    # ---------------- cmpF: per-flight bias check (predicted vs true turn fraction)
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.4)); pf = {}
    for a_, key in zip(ax.flat, ORDER):
        b = M[key]; pf[key] = []
        for sp, col in [("val", "tab:orange"), ("test", "tab:green")]:
            xs, ys = [], []
            for fid in split[sp]:
                d = dfa[(dfa.flight_id == fid) & dfa.keep]; X = (d[b["feats"]].to_numpy(float) - b["mu"]) / b["sd"]
                xs.append(d.label.mean()); ys.append(float((b["f"](X) >= 0).mean())); pf[key].append(dict(split=sp, flight=int(fid), true_turn=xs[-1], pred_turn=ys[-1]))
            a_.scatter(xs, ys, c=col, label=f"{sp} flights")
        a_.plot([0, 1], [0, 1], "k:"); a_.set_xlim(0, 1); a_.set_ylim(0, 1); a_.set_xlabel("true turn fraction"); a_.set_ylabel("predicted turn fraction"); a_.set_title(LABEL[key], fontsize=8)
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Comparison F - Per-flight check: does the model track each flight's real turn fraction?"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpF_per_flight.png"); plt.close(fig); R["per_flight"] = pf

    # ---------------- cmpG: seed robustness of the MLP depths
    SD = {k: [dict(seed=INIT_SEED, val_loss=runs[k]["best_val_loss"], test_acc=EV[k]["test"]["acc"], test_auc=EV[k]["test"]["auc"], epoch=runs[k]["best_epoch"])] for k in MLPS}
    for key in MLPS:
        for sd_ in range(INIT_SEED + 1, INIT_SEED + N_SEEDS):
            r = train_mlp(*sets["train"], *sets["val"], hidden=(HP["width"],) * nhid(key), seed=sd_); z = r["net"].forward(sets["test"][0]); y = sets["test"][1]
            SD[key].append(dict(seed=sd_, val_loss=r["best_val_loss"], test_acc=metrics(y, (z >= 0).astype(float))["acc"], test_auc=roc(y, z)[2], epoch=r["best_epoch"]))
        print(f"[{time.time()-T0:5.0f}s] seeds {key}: test acc " + " ".join(f"{d['test_acc']:.3f}" for d in SD[key]))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a_, (m_, t_) in zip(ax, [("val_loss", "best validation BCE"), ("test_acc", "test accuracy"), ("test_auc", "test ROC-AUC")]):
        for i, key in enumerate(MLPS):
            v = [d[m_] for d in SD[key]]; a_.scatter([i] * len(v), v, c=MCOL[key], alpha=.7); a_.errorbar(i, np.mean(v), yerr=np.std(v), c="k", capsize=5, marker="_", ms=14)
        a_.set_xticks(range(4)); a_.set_xticklabels([f"{nhid(k)} hidden" for k in MLPS]); a_.set_ylabel(t_); a_.set_title(t_)
    fig.suptitle(f"Comparison G - Seed robustness: {N_SEEDS} random initialisations per depth (dots = seeds, bar = mean +/- std)"); fig.tight_layout()
    fig.savefig(f"{FIG}/cmpG_seed_robustness.png"); plt.close(fig); R["seed_robustness"] = SD

    R["width_sweep"] = width_sweep(sets, T0)
    json.dump(R, open(os.path.join(OUT, f"mlp_results{SUF}.json"), "w"), indent=1, default=lambda o: float(o))
    print(f"\nDONE in {time.time()-T0:.0f}s  ->  {FIG}")


if __name__ == "__main__":
    main()