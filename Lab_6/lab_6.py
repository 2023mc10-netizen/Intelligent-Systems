#!/usr/bin/env python3
"""
Switching Kalman Filter (SKF) vs ordinary Kalman Filters
12-state quadcopter, hidden flight modes H/F/T/C.

GUI     :  python skf_quadcopter_lab.py
Headless:  python skf_quadcopter_lab.py --nogui [--seed 42] [--rscale 1] [--kf 0-3] [--rassumed k]
                                        [--traj "H:30,F:40,T:30,C:30,H:30"] [--random 160]
                                        [--x0 "0,0,2"] [--sweep] [--gif out.gif] [--csv m.csv]

Requires: numpy, matplotlib (tkinter for the GUI).

Custom trajectory format:  MODE:steps  separated by commas, MODE in H F T C (or Hover/Forward/Turn/Climb).
                           "F:4s" means 4 seconds (= 40 steps).   e.g.  H:20,F:4s,T:30,C:30
In the GUI, the "Trajectory builder" tab edits the same schedule visually (add / insert / reorder / delete
segments, live noise-free preview of the path) and the left control panel and Metrics tab scroll.

SKF algorithm: IMM (Interacting Multiple Model), one Gaussian N(m_s, P_s) per mode
  1. Mix:     c_s = sum_j Pi[j,s] w(j);   mu[j,s] = Pi[j,s] w(j) / c_s
              m0_s = sum_j mu[j,s] m_j;   P0_s = sum_j mu[j,s] (P_j + (m_j-m0_s)(m_j-m0_s)^T)
  2. Filter:  KF step per mode with (F_s, b_s, Q_s), giving m_s, P_s, innovation nu_s, S_s
              L_s = N(nu_s ; 0, S_s)
  3. Mode:    w_t(s) ∝ L_s * c_s
  4. Output:  m = sum_s w_t(s) m_s   (moment-matched mixture)

Accuracy score per state (our definition):  acc = 100 * max(0, 1 - RMSE / std(true state over the run))
  100 % = perfect, 0 % = no better than guessing the state's mean.
"""
import argparse
import csv
import os
import re
import time
import numpy as np
from matplotlib.figure import Figure

# ----------------------------------------------------------------------------
# 1. Model definition (straight from the lab sheet)
# ----------------------------------------------------------------------------
DT = 0.1
G = 9.81
MODES = ["H", "F", "T", "C"]
MODE_NAMES = {"H": "Hover", "F": "Forward", "T": "Turn", "C": "Climb"}
MODE_COLORS = {"H": "tab:green", "F": "tab:blue", "T": "tab:orange", "C": "tab:purple"}
ALPHA = {"H": 0.98, "F": 0.995, "T": 0.99, "C": 0.995}
BETA = {"H": 0.80, "F": 0.90, "T": 0.97, "C": 0.90}

STATE_LABELS = ["x", "y", "z", "v_x", "v_y", "v_z", "phi", "theta", "psi", "p", "q", "r"]
STATE_MATH = [r"$x$", r"$y$", r"$z$", r"$v_x$", r"$v_y$", r"$v_z$",
              r"$\phi$", r"$\theta$", r"$\psi$", r"$p$", r"$q$", r"$r$"]
STATE_UNITS = ["m", "m", "m", "m/s", "m/s", "m/s", "rad", "rad", "rad", "rad/s", "rad/s", "rad/s"]


def make_F(alpha, beta):
    F = np.eye(12)
    F[0, 3] = F[1, 4] = F[2, 5] = DT          # position <- velocity
    F[3, 3] = F[4, 4] = F[5, 5] = alpha        # velocity damping
    F[3, 7] = G * DT                           # vx <- theta
    F[4, 6] = -G * DT                          # vy <- phi
    F[6, 9] = F[7, 10] = F[8, 11] = DT         # angle <- rate
    F[9, 9] = F[10, 10] = F[11, 11] = beta     # rate damping
    return F


def make_b(mode):
    b = np.zeros(12)
    if mode == "F":
        b[3] = 0.12    # delta v_x
    elif mode == "T":
        b[11] = 0.06   # delta r
    elif mode == "C":
        b[5] = 0.10    # delta v_z
    return b


_Q_STD = {
    "H": [0.002, 0.002, 0.002, 0.02, 0.02, 0.02, 0.001, 0.001, 0.002, 0.005, 0.005, 0.005],
    "F": [0.003, 0.003, 0.003, 0.04, 0.03, 0.03, 0.002, 0.003, 0.003, 0.008, 0.008, 0.008],
    "T": [0.003, 0.003, 0.003, 0.04, 0.04, 0.03, 0.003, 0.003, 0.004, 0.01, 0.01, 0.015],
    "C": [0.003, 0.003, 0.003, 0.03, 0.03, 0.05, 0.002, 0.002, 0.003, 0.008, 0.008, 0.008],
}

F_S = [make_F(ALPHA[m], BETA[m]) for m in MODES]
B_S = [make_b(m) for m in MODES]
Q_S = [np.diag(np.square(_Q_STD[m])) for m in MODES]

H_MAT = np.zeros((4, 12))
H_MAT[0, 0] = H_MAT[1, 1] = H_MAT[2, 2] = 1.0
H_MAT[3, 8] = 1.0                              # yaw

R0 = np.diag([0.5 ** 2, 0.5 ** 2, 0.3 ** 2, np.deg2rad(3.0) ** 2])

PI = np.array([[0.90, 0.08, 0.01, 0.01],
               [0.05, 0.90, 0.04, 0.01],
               [0.03, 0.04, 0.90, 0.03],
               [0.05, 0.02, 0.03, 0.90]])

DEFAULT_SCHEDULE = [("H", 30), ("F", 40), ("T", 30), ("C", 30), ("H", 30)]
DEFAULT_SCHEDULE_TEXT = "H:30,F:40,T:30,C:30,H:30"
X0 = np.array([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
MAX_STEPS = 3000

P0 = np.diag(np.square([0.5, 0.5, 0.3, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]))
W0 = np.array([0.7, 0.1, 0.1, 0.1])

PRESETS = {
    "Lab default (H-F-T-C-H)": DEFAULT_SCHEDULE_TEXT,
    "Zig-zag": "H:20,F:30,T:20,F:30,T:20,C:30,H:20",
    "Short bursts": "H:15,F:15,T:15,C:15,F:15,T:15,C:15,H:15",
    "Climb, cruise, turn": "H:20,C:40,F:60,T:30,H:20",
    "Long cruise": "H:20,F:120,H:20",
}


# ----------------------------------------------------------------------------
# 2. Trajectory definition (custom schedules, random Markov, initial position)
# ----------------------------------------------------------------------------
_NAME2LET = {"hover": "H", "forward": "F", "turn": "T", "climb": "C"}


def parse_schedule(text):
    """'H:30,F:4s,T:30' -> [('H',30),('F',40),('T',30)].  Raises ValueError with a readable message."""
    toks = [t for t in re.split(r"[,;\s]+", text.strip()) if t]
    if not toks:
        raise ValueError("Empty schedule.")
    out = []
    for tok in toks:
        m = re.match(r"^([A-Za-z]+)[:=](\d+(?:\.\d+)?)(s?)$", tok)
        if not m:
            raise ValueError(f"Cannot read '{tok}'. Use MODE:steps, e.g. F:40 or F:4s")
        name, val, sec = m.group(1), float(m.group(2)), m.group(3) == "s"
        let = _NAME2LET.get(name.lower(), name.upper())
        if let not in MODES:
            raise ValueError(f"Unknown mode '{name}'. Use H, F, T or C.")
        n = int(round(val / DT)) if sec else int(round(val))
        if n < 1:
            raise ValueError(f"Segment '{tok}' is shorter than one step.")
        out.append((let, n))
    if sum(n for _, n in out) > MAX_STEPS:
        raise ValueError(f"Trajectory longer than {MAX_STEPS} steps.")
    return out


def schedule_to_modes(schedule):
    return np.concatenate([[MODES.index(m)] * n for m, n in schedule]).astype(int)


def random_modes(n, seed):
    """Sample a hidden mode sequence from the Markov chain Pi (starts in Hover)."""
    rng = np.random.default_rng(seed + 10_000)
    s, seq = 0, []
    for _ in range(n):
        seq.append(s)
        s = int(rng.choice(4, p=PI[s]))
    return np.array(seq, dtype=int)


def resolve_modes(traj, seed):
    """traj: None | {'kind':'schedule','schedule':[...]} | {'kind':'random','n':N}"""
    if traj is None:
        return schedule_to_modes(DEFAULT_SCHEDULE)
    if traj["kind"] == "random":
        return random_modes(int(traj["n"]), seed)
    return schedule_to_modes(traj["schedule"])


def segments_from_modes(modes):
    """(start, end_exclusive, mode_idx) for every run of identical modes."""
    segs, start = [], 0
    for i in range(1, len(modes) + 1):
        if i == len(modes) or modes[i] != modes[start]:
            segs.append((start, i, int(modes[start])))
            start = i
    return segs


def parse_x0(text):
    parts = [p for p in re.split(r"[,;\s]+", text.strip()) if p]
    if len(parts) != 3:
        raise ValueError("Initial position needs three numbers: x,y,z")
    x0 = X0.copy()
    x0[:3] = [float(p) for p in parts]
    return x0


def schedule_to_text(schedule):
    """[('H',30),('F',40)] -> 'H:30,F:40'  (inverse of parse_schedule for step counts)."""
    return ",".join(f"{m}:{n}" for m, n in schedule)


def preview_path(modes, x0):
    """Noise-free TRUE path for a mode sequence (process noise and sensor noise both off)."""
    x = np.asarray(x0, dtype=float).copy()
    X = np.zeros((len(modes), 12))
    for t, s in enumerate(modes):
        x = F_S[s] @ x + B_S[s]
        X[t] = x
    return X


# ----------------------------------------------------------------------------
# 3. Simulation (instructor side)
# ----------------------------------------------------------------------------
def simulate(seed, rscale=1.0, modes=None, x0=None):
    """Truth + measurements. Normal draws depend only on `seed`, so changing
    rscale rescales the SAME sensor noise (common random numbers -> fair sweep)."""
    modes = schedule_to_modes(DEFAULT_SCHEDULE) if modes is None else np.asarray(modes, dtype=int)
    x = (X0 if x0 is None else np.asarray(x0, dtype=float)).copy()
    T = len(modes)
    rng = np.random.default_rng(seed)
    wn = rng.standard_normal((T, 12))
    vn = rng.standard_normal((T, 4))
    X = np.zeros((T, 12))
    for t in range(T):
        s = modes[t]
        x = F_S[s] @ x + B_S[s] + np.sqrt(np.diag(Q_S[s])) * wn[t]
        X[t] = x
    R = R0 * rscale
    Z = X @ H_MAT.T + vn * np.sqrt(np.diag(R))
    return X, Z, modes, R


# ----------------------------------------------------------------------------
# 4. Filters (student side)
# ----------------------------------------------------------------------------
def _update(mp, Pp, z, H, R):
    S = H @ Pp @ H.T + R
    nu = z - H @ mp
    K = np.linalg.solve(S, H @ Pp).T            # Pp H^T S^-1   (S, Pp symmetric)
    I_KH = np.eye(len(mp)) - K @ H
    m = mp + K @ nu
    P = I_KH @ Pp @ I_KH.T + K @ R @ K.T        # Joseph form (keeps P PSD)
    return m, P, nu, S


def kalman_filter(Z, F, b, Q, H, R, m0, P0):
    """Task A: ordinary KF, single fixed model."""
    m, P = m0.copy(), P0.copy()
    est = np.zeros((len(Z), len(m0)))
    for t, z in enumerate(Z):
        mp = F @ m + b
        Pp = F @ P @ F.T + Q
        m, P, _, _ = _update(mp, Pp, z, H, R)
        est[t] = m
    return est


def switching_kalman_filter(Z, Fs, bs, Qs, H, R, Pi, m0, P0, w0):
    """Task B: SKF via IMM. One Gaussian per mode (each hypothesis keeps its own memory).
    Returns state estimates (T,12) and P(s_t | z_1:t) (T,4)."""
    K = len(Fs)
    ms = [m0.copy() for _ in range(K)]
    Ps = [P0.copy() for _ in range(K)]
    w = w0.copy()
    est = np.zeros((len(Z), len(m0)))
    probs = np.zeros((len(Z), K))
    for t, z in enumerate(Z):
        c = Pi.T @ w                                    # predicted mode prob c_s
        mu = (Pi * w[:, None]) / c[None, :]             # mu[j,s] = P(s_{t-1}=j | s_t=s)
        new_m, new_P, logL = [], [], np.zeros(K)
        for s in range(K):
            m_mix = sum(mu[j, s] * ms[j] for j in range(K))
            P_mix = sum(mu[j, s] * (Ps[j] + np.outer(ms[j] - m_mix, ms[j] - m_mix)) for j in range(K))
            mp = Fs[s] @ m_mix + bs[s]
            Pp = Fs[s] @ P_mix @ Fs[s].T + Qs[s]
            m_s, P_s, nu, S = _update(mp, Pp, z, H, R)
            new_m.append(m_s)
            new_P.append(P_s)
            _, logdet = np.linalg.slogdet(S)
            logL[s] = -0.5 * (nu @ np.linalg.solve(S, nu) + logdet + len(z) * np.log(2 * np.pi))
        logpost = np.log(c + 1e-300) + logL
        logpost -= logpost.max()
        w = np.exp(logpost)
        w /= w.sum()
        ms, Ps = new_m, new_P
        est[t] = sum(w[s] * ms[s] for s in range(K))
        probs[t] = w
    return est, probs


# ----------------------------------------------------------------------------
# 5. Metrics and experiment runner
# ----------------------------------------------------------------------------
def rmse(est, true):
    return np.sqrt(np.mean((est - true) ** 2, axis=0))


def accuracy_pct(est, true):
    """100*max(0, 1 - RMSE/std(true)): per-state skill score, 0 = no better than the mean."""
    sd = true.std(axis=0)
    return 100 * np.clip(1 - rmse(est, true) / np.maximum(sd, 1e-9), 0, 1)


def detection_delays(mode_hat, segs):
    """Steps after each true switch until the new mode becomes argmax (NaN if never)."""
    out = []
    for start, end, m in segs[1:]:
        hits = np.where(mode_hat[start:end] == m)[0]
        out.append(float(hits[0]) if len(hits) else np.nan)
    return out


KF_MODEL_LABELS = ["Hover (F_H, Q_H)", "Forward (F_F, Q_F)", "Turn (F_T, Q_T)", "Climb (F_C, Q_C)"]


def run_experiment(seed=42, rscale=1.0, kf_model=0, r_assumed=None, traj=None, x0=None):
    """rscale    : TRUE sensor noise = R0 * rscale (the 'noise knob').
    kf_model  : single-mode model used by the plotted ordinary KF (0=H,1=F,2=T,3=C).
    r_assumed : R the FILTERS believe (R0 * r_assumed); None = same as truth.
    traj      : None (lab default) | {'kind':'schedule','schedule':[(mode,steps),..]} | {'kind':'random','n':N}
    x0        : initial 12-vector (truth start AND filter start)."""
    x0 = X0.copy() if x0 is None else np.asarray(x0, dtype=float)
    modes_in = resolve_modes(traj, seed)
    X, Z, modes, R = simulate(seed, rscale, modes_in, x0)
    R_f = R0 * (rscale if r_assumed is None else r_assumed)
    kf_all = [kalman_filter(Z, F_S[s], B_S[s], Q_S[s], H_MAT, R_f, x0, P0) for s in range(4)]
    skf, probs = switching_kalman_filter(Z, F_S, B_S, Q_S, H_MAT, R_f, PI, x0, P0, W0)
    mode_hat = probs.argmax(axis=1)
    segs = segments_from_modes(modes)
    return dict(
        seed=seed, rscale=rscale, r_assumed=rscale if r_assumed is None else r_assumed,
        x0=x0, T=len(modes), t=np.arange(len(modes)) * DT, X=X, Z=Z, modes=modes, segs=segs,
        kf_model=kf_model, kf_label=f"KF-{MODES[kf_model]}", kf_all=kf_all, kf=kf_all[kf_model],
        skf=skf, probs=probs, mode_hat=mode_hat,
        sd_true=X.std(axis=0),
        rmse_kf=rmse(kf_all[kf_model], X), rmse_kf_all=np.array([rmse(k, X) for k in kf_all]),
        rmse_skf=rmse(skf, X),
        acc_kf_all=np.array([accuracy_pct(k, X) for k in kf_all]), acc_skf=accuracy_pct(skf, X),
        acc=float(np.mean(mode_hat == modes)),                          # SKF mode accuracy
        kf_mode_acc=[float(np.mean(modes == s)) for s in range(4)],     # what a fixed-mode KF implies
        delays=detection_delays(mode_hat, segs),
    )


def run_sweep(scales=(1, 2, 4, 8), n_runs=20, seed=42, kf_model=0, traj=None, x0=None):
    rows = []
    for k in scales:
        rs = [run_experiment(seed + r, k, kf_model, None, traj, x0) for r in range(n_runs)]
        d = np.concatenate([r["delays"] for r in rs]) if rs else np.array([])
        rows.append(dict(
            scale=k,
            pos_kf=np.mean([r["rmse_kf"][:3].mean() for r in rs]),
            pos_skf=np.mean([r["rmse_skf"][:3].mean() for r in rs]),
            vel_kf=np.mean([r["rmse_kf"][3:6].mean() for r in rs]),
            vel_skf=np.mean([r["rmse_skf"][3:6].mean() for r in rs]),
            acc=np.mean([r["acc"] for r in rs]),
            delay=float(np.nanmean(d)) if np.any(~np.isnan(d)) else np.nan,
            detect_rate=float(np.mean(~np.isnan(d))) if d.size else np.nan,
        ))
    return rows


# ----------------------------------------------------------------------------
# 6. Plotting (all functions take a matplotlib Figure -> work in GUI and headless)
# ----------------------------------------------------------------------------
def _switch_lines(ax, segs):
    for start, _, _ in segs[1:]:
        ax.axvline(start * DT, color="k", ls=":", lw=0.7, alpha=0.6)


def _acc_line(res, i):
    """'acc  KF-H 85.2%  |  SKF 91.0%' for state i (plotted KF vs SKF)."""
    a_kf = res["acc_kf_all"][res["kf_model"]][i]
    return f"acc  {res['kf_label']} {a_kf:.1f}%  |  SKF {res['acc_skf'][i]:.1f}%"


def _acc_mean_text(res):
    a_kf = res["acc_kf_all"][res["kf_model"]].mean()
    return f"mean accuracy over all 12 states:  {res['kf_label']} {a_kf:.1f}%  |  SKF {res['acc_skf'].mean():.1f}%"


def plot_positions(fig, res):
    fig.clear()
    axs = fig.subplots(3, 1, sharex=True)
    t = res["t"]
    for i, ax in enumerate(axs):
        ax.plot(t, res["Z"][:, i], ".", ms=3, color="0.65", label="measurement")
        ax.plot(t, res["X"][:, i], "k", lw=1.8, label="true")
        ax.plot(t, res["kf"][:, i], "--", color="tab:blue", lw=1.3, label=res["kf_label"])
        ax.plot(t, res["skf"][:, i], color="tab:red", lw=1.3, label="SKF")
        _switch_lines(ax, res["segs"])
        ax.set_ylabel(f"{STATE_LABELS[i]} [m]")
        ax.set_title(_acc_line(res, i), fontsize=9, loc="right", pad=3)
        ax.grid(alpha=0.3)
    axs[0].legend(ncol=4, fontsize=8, loc="upper left")
    axs[-1].set_xlabel("time [s]")
    fig.suptitle(f"Position estimation (R x {res['rscale']:g}, seed {res['seed']})\n{_acc_mean_text(res)}")


def plot_hidden(fig, res):
    fig.clear()
    axs = fig.subplots(2, 3, sharex=True)
    t = res["t"]
    for k, idx in enumerate([3, 4, 5, 6, 7, 8]):
        ax = axs[k // 3, k % 3]
        if idx == 8:
            ax.plot(t, res["Z"][:, 3], ".", ms=3, color="0.65", label="measurement")
        ax.plot(t, res["X"][:, idx], "k", lw=1.8, label="true")
        ax.plot(t, res["kf"][:, idx], "--", color="tab:blue", lw=1.2, label=res["kf_label"])
        ax.plot(t, res["skf"][:, idx], color="tab:red", lw=1.2, label="SKF")
        _switch_lines(ax, res["segs"])
        ax.set_title(STATE_MATH[idx] + f" [{STATE_UNITS[idx]}]\n" + _acc_line(res, idx), fontsize=9)
        ax.grid(alpha=0.3)
        if k >= 3:
            ax.set_xlabel("time [s]")
    axs[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Hidden-state estimation (velocities, attitude)\n" + _acc_mean_text(res))


def plot_modes(fig, res):
    fig.clear()
    ax1, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
    t, segs = res["t"], res["segs"]
    for start, end, m in segs:
        ax1.axvspan(start * DT, end * DT, color=MODE_COLORS[MODES[m]], alpha=0.10)
    for s, name in enumerate(MODES):
        ax1.plot(t, res["probs"][:, s], color=MODE_COLORS[name], lw=1.6,
                 label=f"P({name}) {MODE_NAMES[name]}")
    _switch_lines(ax1, segs)
    ax1.set_ylabel(r"$P(s_t \mid z_{1:t})$")
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax1.grid(alpha=0.3)
    sw = [s * DT for s, _, _ in segs[1:]]
    sw_txt = ", ".join(f"{x:g}" for x in sw) + " s" if 0 < len(sw) <= 8 else f"{len(sw)} switches"
    ax1.set_title(f"Mode inference  -  accuracy {res['acc'] * 100:.1f}%  (shaded = true mode; switches at {sw_txt})")
    ax2.step(t, res["modes"], where="post", color="k", lw=2.0, label="true")
    ax2.step(t, res["mode_hat"], where="post", color="tab:red", lw=1.2, ls="--", label="SKF argmax")
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(MODES)
    ax2.set_xlabel("time [s]")
    ax2.legend(fontsize=8, ncol=2, loc="upper right")
    ax2.grid(alpha=0.3)
    _switch_lines(ax2, segs)


def plot_sweep(fig, rows):
    fig.clear()
    a1, a2, a3 = fig.subplots(1, 3)
    k = [r["scale"] for r in rows]
    a1.plot(k, [r["pos_kf"] for r in rows], "o--", color="tab:blue", label="KF")
    a1.plot(k, [r["pos_skf"] for r in rows], "o-", color="tab:red", label="SKF")
    a1.set_title("Mean position RMSE [m]")
    a1.legend()
    a2.plot(k, [r["vel_kf"] for r in rows], "o--", color="tab:blue", label="KF")
    a2.plot(k, [r["vel_skf"] for r in rows], "o-", color="tab:red", label="SKF")
    a2.set_title("Mean velocity RMSE [m/s]")
    a2.legend()
    a3.plot(k, [100 * r["acc"] for r in rows], "o-", color="tab:green", label="mode accuracy [%]")
    a3b = a3.twinx()
    a3b.plot(k, [r["delay"] for r in rows], "s--", color="tab:orange", label="mean delay [steps]")
    a3.set_title("SKF mode inference")
    a3.set_ylabel("accuracy [%]", color="tab:green")
    a3b.set_ylabel("detection delay [steps]", color="tab:orange")
    for ax in (a1, a2, a3):
        ax.set_xscale("log", base=2)
        ax.set_xticks(k)
        ax.set_xticklabels([f"{x:g}R" for x in k])
        ax.grid(alpha=0.3)
    fig.suptitle("Sensor-quality extension (averaged over Monte-Carlo runs)")


def plot_traj_preview(fig, schedule, x0):
    """Noise-free preview of the true path for a schedule [(mode, steps), ...] (used by the trajectory builder)."""
    fig.clear()
    if not schedule:
        fig.text(0.5, 0.5, "Add at least one segment to see the preview", ha="center", va="center",
                 fontsize=12, color="0.4")
        return
    modes = schedule_to_modes(schedule)
    T = len(modes)
    X = preview_path(modes, x0)
    t = np.arange(T) * DT
    segs = segments_from_modes(modes)
    gs = fig.add_gridspec(4, 1, height_ratios=[3, 3, 3, 0.9])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    for ax in (ax1, ax2, ax3):
        for s, e, m in segs:
            ax.axvspan(s * DT, e * DT, color=MODE_COLORS[MODES[m]], alpha=0.12, lw=0)
        _switch_lines(ax, segs)
        ax.grid(alpha=0.3)
        ax.tick_params(labelbottom=False)
    for i, c in zip((0, 1, 2), ("tab:blue", "tab:orange", "tab:green")):
        ax1.plot(t, X[:, i], color=c, lw=1.6, label=STATE_LABELS[i])
    for i, c in zip((3, 4, 5), ("tab:blue", "tab:orange", "tab:green")):
        ax2.plot(t, X[:, i], color=c, lw=1.6, label=STATE_LABELS[i])
    ax3.plot(t, np.rad2deg(X[:, 8]), color="tab:red", lw=1.6, label="yaw")
    ax1.set_ylabel("position [m]")
    ax2.set_ylabel("velocity [m/s]")
    ax3.set_ylabel("yaw [deg]")
    ax1.legend(ncol=3, fontsize=8, loc="upper left")
    ax2.legend(ncol=3, fontsize=8, loc="upper left")
    for s, e, m in segs:
        ax4.barh(0, (e - s) * DT, left=s * DT, height=1.0, color=MODE_COLORS[MODES[m]], alpha=0.9,
                 edgecolor="white", lw=0.8)
        if (e - s) >= max(3, 0.03 * T):
            ax4.text((s + e) / 2 * DT, 0, MODES[m], ha="center", va="center", color="white", fontweight="bold")
    ax4.set_yticks([])
    ax4.set_xlim(0, T * DT)
    ax4.set_xlabel("time [s]")
    fig.suptitle(f"Noise-free preview of the true path  -  {T} steps ({T * DT:.1f} s), "
                 f"{len(segs) - 1} switches, x0 = ({x0[0]:g}, {x0[1]:g}, {x0[2]:g})", fontsize=10)


# ----------------------------------------------------------------------------
# 7. Text reports
# ----------------------------------------------------------------------------
def _best_star(vals_row):
    """index of the lowest value (used to star the best filter)."""
    return int(np.argmin(vals_row))


def metric_rows(res, kind):
    """kind 'rmse' or 'acc'. Returns list of (state, unit, sigma, [KF-H,KF-F,KF-T,KF-C,SKF], best_idx)."""
    rm = np.vstack([res["rmse_kf_all"], res["rmse_skf"][None, :]])          # 5 x 12
    M = rm if kind == "rmse" else np.vstack([res["acc_kf_all"], res["acc_skf"][None, :]])
    rows = []
    for i in range(12):
        rows.append((STATE_LABELS[i], STATE_UNITS[i], res["sd_true"][i], M[:, i], _best_star(rm[:, i])))
    return rows


def metrics_table_text(res, kind="rmse"):
    title = "RMSE" if kind == "rmse" else "ACCURACY [%]  = 100*max(0, 1 - RMSE/std_true)"
    hdr = f"{'state':<7}{'unit':<6}{'std_true':>9}{'KF-H':>9}{'KF-F':>9}{'KF-T':>9}{'KF-C':>9}{'SKF':>9}"
    lines = [title, hdr, "-" * len(hdr)]
    for st, un, sd, v, b in metric_rows(res, kind):
        f = (lambda x: f"{x:.4f}") if kind == "rmse" else (lambda x: f"{x:.1f}")
        cells = "".join(f"{(f(x) + ('*' if j == b else '')):>9}" for j, x in enumerate(v))
        lines.append(f"{st:<7}{un:<6}{sd:>9.4f}{cells}")
    if kind == "acc":
        M = np.vstack([res["acc_kf_all"], res["acc_skf"][None, :]])
        lines.append("-" * len(hdr))
        lines.append(f"{'mean':<7}{'':<6}{'':>9}" + "".join(f"{x:>9.1f}" for x in M.mean(axis=1)))
    lines.append("(* = lowest RMSE for that state)")
    return "\n".join(lines)


def summary_text(res):
    segs = res["segs"]
    d = res["delays"]
    if 0 < len(d) <= 6:
        names = [f"{MODES[segs[k][2]]}->{MODES[segs[k + 1][2]]}@{segs[k + 1][0] * DT:g}s" for k in range(len(d))]
        dtxt = ", ".join(f"{n}: {'missed' if np.isnan(x) else f'{x:.0f}'}" for n, x in zip(names, d))
        dtxt = f"detection delay [steps] -> {dtxt}"
    elif len(d):
        ok = [x for x in d if not np.isnan(x)]
        dtxt = (f"detection delay: mean {np.mean(ok):.1f} steps, detected {len(ok)}/{len(d)} switches"
                if ok else f"detection delay: 0/{len(d)} switches detected")
    else:
        dtxt = "no mode switches in this trajectory"
    kf_acc = "  ".join(f"{m} {100 * a:.1f}%" for m, a in zip(MODES, res["kf_mode_acc"]))
    return (f"Trajectory: {res['T']} steps ({res['T'] * DT:.1f} s), {len(segs) - 1} switches   "
            f"x0 = ({res['x0'][0]:g}, {res['x0'][1]:g}, {res['x0'][2]:g})\n"
            f"Sensor noise R x {res['rscale']:g}   (filters assume R x {res['r_assumed']:g})\n"
            f"Plotted ordinary KF: {KF_MODEL_LABELS[res['kf_model']]}\n"
            f"SKF mode accuracy: {res['acc'] * 100:.1f}%   |   {dtxt}\n"
            f"Fixed-mode KF implied mode accuracy (fraction of time its mode is the true one): {kf_acc}")


def metrics_csv(res, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# seed", res["seed"], "R scale", res["rscale"], "steps", res["T"]])
        for kind, name in (("rmse", "RMSE"), ("acc", "ACCURACY_PCT")):
            w.writerow([])
            w.writerow([name])
            w.writerow(["state", "unit", "std_true", "KF-H", "KF-F", "KF-T", "KF-C", "SKF"])
            for st, un, sd, v, _ in metric_rows(res, kind):
                w.writerow([st, un, f"{sd:.6f}"] + [f"{x:.6f}" for x in v])
        w.writerow([])
        w.writerow(["SKF mode accuracy", f"{res['acc']:.4f}"])
        for m, a in zip(MODES, res["kf_mode_acc"]):
            w.writerow([f"KF-{m} implied mode accuracy", f"{a:.4f}"])


def sweep_table_text(rows):
    hdr = (f"{'R scale':<8}{'posKF':>8}{'posSKF':>8}{'velKF':>8}{'velSKF':>8}"
           f"{'acc %':>8}{'delay':>8}{'detect':>8}")
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(f"{r['scale']:<8g}{r['pos_kf']:>8.3f}{r['pos_skf']:>8.3f}{r['vel_kf']:>8.3f}"
                     f"{r['vel_skf']:>8.3f}{100 * r['acc']:>8.1f}{r['delay']:>8.1f}{100 * r['detect_rate']:>7.0f}%")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 8. Drone animation (pure matplotlib -> used by the GUI and by the GIF export)
# ----------------------------------------------------------------------------
def _rot(phi, theta, psi):
    cx, sx = np.cos(phi), np.sin(phi)
    cy, sy = np.cos(theta), np.sin(theta)
    cz, sz = np.cos(psi), np.sin(psi)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx                          # body -> world (Z-Y-X Euler)


_CIRC = np.linspace(0, 2 * np.pi, 18)


def drone_geometry(p, phi, theta, psi, L):
    """X-frame quadcopter: 2 arms + 4 rotor discs + nose line, as 3xN world-frame arrays."""
    Rm = _rot(phi, theta, psi)
    d = L / np.sqrt(2)
    rot = np.array([[d, d, 0], [-d, -d, 0], [d, -d, 0], [-d, d, 0]]).T
    pieces = [np.c_[rot[:, 0], rot[:, 1]], np.c_[rot[:, 2], rot[:, 3]]]
    rr = 0.42 * L
    for k in range(4):
        pieces.append(rot[:, k:k + 1] + rr * np.vstack([np.cos(_CIRC), np.sin(_CIRC), np.zeros_like(_CIRC)]))
    pieces.append(np.c_[np.zeros(3), [1.2 * L, 0, 0]])          # nose = heading (yaw)
    return [Rm @ pc + np.asarray(p)[:, None] for pc in pieces]


class Animator:
    """Builds the animation scene on `fig` and redraws it for any frame index."""

    def __init__(self, fig, res):
        from matplotlib.colors import to_rgb
        from matplotlib.lines import Line2D
        self.fig, self.res, self.T = fig, res, len(res["t"])
        X, E, K, Z, x0 = res["X"], res["skf"], res["kf"], res["Z"], res["x0"]
        fig.clear()
        gs = fig.add_gridspec(3, 2, width_ratios=[1.7, 1], height_ratios=[3, 3, 1.2])
        self.ax3 = fig.add_subplot(gs[0:2, 0], projection="3d")
        self.axt = fig.add_subplot(gs[0, 1])
        self.axb = fig.add_subplot(gs[1, 1])
        self.axs = fig.add_subplot(gs[2, :])
        self.sup = fig.suptitle("", fontsize=12, fontweight="bold")

        # --- scene bounds: x/y share one scale (so yaw looks right), z gets its own span
        pts = np.vstack([X[:, :3], E[:, :3], Z[:, :3], x0[:3]])
        lo, hi = pts.min(0), pts.max(0)
        c = (lo + hi) / 2
        half = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 2.0
        zhalf = max((hi[2] - lo[2]) / 2 + 1.0, 0.25 * half)
        self.L = 0.09 * half                                    # drone arm length (exaggerated)
        a3, at = self.ax3, self.axt

        # --- ground-truth path (ghost, full) + progressive trails
        a3.plot(*X[:, :3].T, color="0.75", lw=1.0, ls=":")
        at.plot(X[:, 0], X[:, 1], color="0.75", lw=1.0, ls=":")
        col = dict(true="k", skf="tab:red", kf="tab:blue")
        self.tr3, self.tr2 = {}, {}
        for key, lw in (("true", 2.0), ("skf", 1.6), ("kf", 1.2)):
            ls = "--" if key == "kf" else "-"
            self.tr3[key], = a3.plot([], [], [], color=col[key], lw=lw, ls=ls)
            self.tr2[key], = at.plot([], [], color=col[key], lw=lw, ls=ls)
        self.m3, = a3.plot([], [], [], ".", color="0.6", ms=3)
        self.m2, = at.plot([], [], ".", color="0.6", ms=3)
        a3.scatter(*x0[:3], color="tab:green", s=40, zorder=5)
        at.plot(x0[0], x0[1], "o", color="tab:green", ms=7)

        # --- drones (true & SKF estimate), KF marker
        self.dr = {k: [a3.plot([], [], [], color=col[k], lw=lw)[0] for _ in range(7)]
                   for k, lw in (("true", 2.0), ("skf", 1.5))}
        for k in self.dr:
            self.dr[k][-1].set_linewidth(4)
        self.kf3, = a3.plot([], [], [], "o", color="tab:blue", ms=6)
        self.kf2, = at.plot([], [], "o", color="tab:blue", ms=6)
        self.hd, self.dot2 = {}, {}
        for k in ("true", "skf"):
            self.hd[k], = at.plot([], [], color=col[k], lw=3)
            self.dot2[k], = at.plot([], [], "o", color=col[k], ms=6)

        a3.set_xlim(c[0] - half, c[0] + half)
        a3.set_ylim(c[1] - half, c[1] + half)
        a3.set_zlim(c[2] - zhalf, c[2] + zhalf)
        a3.set_box_aspect((1, 1, zhalf / half))
        a3.set_xlabel("x [m]")
        a3.set_ylabel("y [m]")
        a3.set_zlabel("z [m]")
        a3.view_init(elev=24, azim=-58)
        a3.legend(handles=[
            Line2D([], [], color="0.75", ls=":", label="true path (full)"),
            Line2D([], [], color="k", lw=2, label="true drone"),
            Line2D([], [], color="tab:red", lw=1.6, label="SKF estimate"),
            Line2D([], [], color="tab:blue", ls="--", marker="o", label=res["kf_label"] + " estimate"),
            Line2D([], [], color="0.6", marker=".", ls="", label="measurements"),
        ], loc="upper left", fontsize=8)

        at.set_xlim(c[0] - half, c[0] + half)
        at.set_ylim(c[1] - half, c[1] + half)
        at.set_aspect("equal", adjustable="box")
        at.set_title("Top view (x-y), nose = yaw", fontsize=9)
        at.grid(alpha=0.3)

        # --- what the system detects: mode probabilities vs ground truth
        ab = self.axb
        self.bars = ab.bar(range(4), [0] * 4, color=[MODE_COLORS[m] for m in MODES], alpha=0.85)
        self.true_mark, = ab.plot([], [], "v", color="k", ms=13)
        ab.set_ylim(0, 1.18)
        ab.set_xticks(range(4))
        ab.set_xticklabels([f"{m}\n{MODE_NAMES[m]}" for m in MODES], fontsize=8)
        ab.set_ylabel(r"$P(s_t\mid z_{1:t})$")
        ab.set_title("SKF belief   (▼ = true mode)", fontsize=9)
        ab.grid(alpha=0.3, axis="y")

        # --- timeline strip: detected (bottom) vs true (top)
        img = np.zeros((2, self.T, 3))
        img[1] = [to_rgb(MODE_COLORS[MODES[m]]) for m in res["modes"]]
        img[0] = [to_rgb(MODE_COLORS[MODES[m]]) for m in res["mode_hat"]]
        asx = self.axs
        asx.imshow(img, aspect="auto", extent=[0, self.T * DT, 0, 2], origin="lower",
                   interpolation="nearest")
        asx.set_yticks([0.5, 1.5])
        asx.set_yticklabels(["detected", "true"], fontsize=8)
        asx.set_xlabel("time [s]")
        self.cur = asx.axvline(0, color="k", lw=2)

        self.groups = dict(
            kf=[self.tr3["kf"], self.tr2["kf"], self.kf3, self.kf2],
            skf=[self.tr3["skf"], self.tr2["skf"], self.hd["skf"], self.dot2["skf"]] + self.dr["skf"],
            meas=[self.m3, self.m2],
        )
        self.draw_frame(0)

    def set_visibility(self, kf=True, skf=True, meas=True):
        for name, on in (("kf", kf), ("skf", skf), ("meas", meas)):
            for a in self.groups[name]:
                a.set_visible(on)

    def draw_frame(self, i):
        i = int(np.clip(i, 0, self.T - 1))
        r = self.res
        X, E, K, Z = r["X"], r["skf"], r["kf"], r["Z"]
        for key, arr in (("true", X), ("skf", E), ("kf", K)):
            self.tr3[key].set_data_3d(arr[:i + 1, 0], arr[:i + 1, 1], arr[:i + 1, 2])
            self.tr2[key].set_data(arr[:i + 1, 0], arr[:i + 1, 1])
        self.m3.set_data_3d(Z[:i + 1, 0], Z[:i + 1, 1], Z[:i + 1, 2])
        self.m2.set_data(Z[:i + 1, 0], Z[:i + 1, 1])
        self.kf3.set_data_3d([K[i, 0]], [K[i, 1]], [K[i, 2]])
        self.kf2.set_data([K[i, 0]], [K[i, 1]])
        for key, arr in (("true", X), ("skf", E)):
            geo = drone_geometry(arr[i, :3], arr[i, 6], arr[i, 7], arr[i, 8], self.L)
            for ln, g in zip(self.dr[key], geo):
                ln.set_data_3d(g[0], g[1], g[2])
            x, y, psi = arr[i, 0], arr[i, 1], arr[i, 8]
            self.hd[key].set_data([x, x + 1.6 * self.L * np.cos(psi)], [y, y + 1.6 * self.L * np.sin(psi)])
            self.dot2[key].set_data([x], [y])
        for b, h in zip(self.bars, r["probs"][i]):
            b.set_height(h)
        self.true_mark.set_data([r["modes"][i]], [1.08])
        self.cur.set_xdata([i * DT, i * DT])
        ts, ds = MODES[r["modes"][i]], MODES[r["mode_hat"][i]]
        ok = ts == ds
        self.sup.set_text(f"t = {i * DT:4.1f} s     true: {MODE_NAMES[ts]}     "
                          f"detected: {MODE_NAMES[ds]}  {'✓' if ok else '✗'}")
        self.sup.set_color("tab:green" if ok else "tab:red")


def save_gif(res, path, step=2, fps=10, dpi=70):
    """Render the animation to a GIF on a private figure (does not disturb the GUI)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    fig = Figure(figsize=(11, 6.5), constrained_layout=True)
    an = Animator(fig, res)
    fa = FuncAnimation(fig, lambda k: an.draw_frame(k * step), frames=range((res["T"] - 1) // step + 1))
    fa.save(path, writer=PillowWriter(fps=fps), dpi=dpi)


# ----------------------------------------------------------------------------
# 9. GUI
# ----------------------------------------------------------------------------
def launch_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.colors import to_hex, to_rgb

    scrollers = []                                   # every ScrollFrame, for the global mouse-wheel handler

    class ScrollFrame(ttk.Frame):
        """Vertically scrolling container: put your widgets in `.inner`.
        fit_width=True -> the canvas is as wide as its content (side panels)."""

        def __init__(self, parent, fit_width=False):
            super().__init__(parent)
            self.fit_width = fit_width
            bg = ttk.Style().lookup("TFrame", "background") or self.winfo_toplevel().cget("background")
            self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=bg,
                                    yscrollincrement=20)
            self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
            self.canvas.configure(yscrollcommand=self.vbar.set)
            self.vbar.pack(side="right", fill="y")
            self.canvas.pack(side="left", fill="both", expand=True)
            self.inner = ttk.Frame(self.canvas)
            self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
            self.inner.bind("<Configure>", self._on_inner)
            self.canvas.bind("<Configure>", self._on_canvas)
            scrollers.append(self)

        def _on_inner(self, _event=None):
            w, h = self.inner.winfo_reqwidth(), self.inner.winfo_reqheight()
            self.canvas.configure(scrollregion=(0, 0, w, h))
            if self.fit_width:
                self.canvas.configure(width=w)

        def _on_canvas(self, event):
            self.canvas.itemconfigure(self._win, width=event.width)

        def contains(self, widget):
            while widget is not None:
                if widget is self.inner or widget is self.canvas:
                    return True
                widget = getattr(widget, "master", None)
            return False

        def scroll(self, units):
            if self.inner.winfo_reqheight() > self.canvas.winfo_height():
                self.canvas.yview_scroll(units, "units")

    def _on_wheel(event):
        """One global handler: scroll whichever ScrollFrame is under the pointer."""
        try:
            w = event.widget.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return
        if w is None or isinstance(w, (ttk.Combobox, tk.Scale)) or getattr(w, "_own_scroll", False):
            return                                    # widgets that scroll / change value by themselves
        if event.num == 4:
            units = -3
        elif event.num == 5:
            units = 3
        else:                                         # Windows: +-120 per notch, macOS: small integers
            units = -int(event.delta / 120) * 3 if abs(event.delta) >= 120 else -int(event.delta) * 3
        for sf in scrollers:
            if sf.contains(w):
                sf.scroll(units)
                return

    class TrajBuilder(ttk.Frame):
        """Visual editor for a custom mode schedule + live noise-free preview of the true path."""

        MODE_CHOICES = [f"{m} - {MODE_NAMES[m]}" for m in MODES]

        def __init__(self, parent, app):
            super().__init__(parent)
            self.app = app
            self.segs = [[m, n] for m, n in DEFAULT_SCHEDULE]          # list of [mode letter, steps]
            self.mode_var = tk.StringVar(value=self.MODE_CHOICES[1])
            self.dur_var = tk.StringVar(value="30")
            self.unit_var = tk.StringVar(value="steps")
            self.info_var = tk.StringVar()
            self.preset_var = tk.StringVar(value=list(PRESETS)[0])
            self._loading = False

            left = ScrollFrame(self, fit_width=True)
            left.pack(side="left", fill="y")
            p = ttk.Frame(left.inner, padding=8)
            p.pack(fill="both", expand=True)

            ttk.Label(p, text="Custom trajectory builder", font=("", 11, "bold")).pack(anchor="w")
            ttk.Label(p, text="Segments are flown top to bottom.  1 step = 0.1 s.",
                      foreground="gray40").pack(anchor="w", pady=(0, 4))

            # ---- segment list
            lf = ttk.Frame(p)
            lf.pack(fill="x")
            cols = ("n", "mode", "steps", "sec", "start")
            self.tree = ttk.Treeview(lf, columns=cols, show="headings", height=11, selectmode="browse")
            for c, h, w in zip(cols, ["#", "Mode", "Steps", "Sec", "Start [s]"], [30, 90, 55, 55, 70]):
                self.tree.heading(c, text=h)
                self.tree.column(c, width=w, anchor="center")
            vb = ttk.Scrollbar(lf, orient="vertical", command=self.tree.yview)
            self.tree.configure(yscrollcommand=vb.set)
            self.tree.pack(side="left", fill="x", expand=True)
            vb.pack(side="right", fill="y")
            self.tree._own_scroll = True
            for m in MODES:
                self.tree.tag_configure(m, background=self._tint(m))
            self.tree.bind("<<TreeviewSelect>>", self._on_select)

            # ---- segment editor
            ttk.Label(p, text="Segment").pack(anchor="w", pady=(10, 0))
            ef = ttk.Frame(p)
            ef.pack(fill="x")
            ttk.Combobox(ef, textvariable=self.mode_var, values=self.MODE_CHOICES, width=13,
                         state="readonly").pack(side="left")
            ttk.Entry(ef, textvariable=self.dur_var, width=7).pack(side="left", padx=4)
            ttk.Combobox(ef, textvariable=self.unit_var, values=["steps", "seconds"], width=8,
                         state="readonly").pack(side="left")

            qf = ttk.Frame(p)
            qf.pack(fill="x", pady=(6, 0))
            ttk.Label(qf, text="Quick add:").pack(side="left")
            for m in MODES:
                tk.Button(qf, text=f"+ {m}", width=4, bg=to_hex(MODE_COLORS[m]), fg="white",
                          activeforeground="white", relief="flat",
                          command=lambda mm=m: self.add(mm)).pack(side="left", padx=2)

            bf = ttk.Frame(p)
            bf.pack(fill="x", pady=(8, 0))
            btns = [("Add at end", self.add), ("Insert before", self.insert),
                    ("Update selected", self.update_sel), ("Duplicate", self.duplicate),
                    ("Delete", self.delete), ("Clear all", self.clear),
                    ("Move up", lambda: self.move(-1)), ("Move down", lambda: self.move(1))]
            for k, (txt, cmd) in enumerate(btns):
                ttk.Button(bf, text=txt, command=cmd, width=15).grid(row=k // 2, column=k % 2, padx=2, pady=2)

            ttk.Label(p, textvariable=self.info_var, wraplength=250, justify="left").pack(anchor="w", pady=(8, 0))

            ttk.Separator(p).pack(fill="x", pady=10)
            ttk.Label(p, text="Start from").pack(anchor="w")
            pc = ttk.Combobox(p, textvariable=self.preset_var, values=list(PRESETS), width=28, state="readonly")
            pc.pack(anchor="w")
            pc.bind("<<ComboboxSelected>>", lambda e: self.load_text(PRESETS[self.preset_var.get()]))
            ttk.Button(p, text="Random sequence (Markov, current seed/steps)",
                       command=self.load_random).pack(fill="x", pady=(6, 0))
            ff = ttk.Frame(p)
            ff.pack(fill="x", pady=(4, 0))
            ttk.Button(ff, text="Load file...", command=self.load_file).pack(side="left", fill="x", expand=True)
            ttk.Button(ff, text="Save file...", command=self.save_file).pack(side="left", fill="x", expand=True)

            ttk.Separator(p).pack(fill="x", pady=10)
            ttk.Button(p, text="Run with this trajectory", command=self.run).pack(fill="x")
            ttk.Label(p, text="Seed, noise and initial position come from the\nleft control panel.",
                      foreground="gray40").pack(anchor="w", pady=(4, 0))

            # ---- preview
            right = ttk.Frame(self)
            right.pack(side="right", fill="both", expand=True)
            self.fig = Figure(figsize=(8, 6.5), constrained_layout=True)
            self.canvas = FigureCanvasTkAgg(self.fig, master=right)
            NavigationToolbar2Tk(self.canvas, right).pack(side="bottom", fill="x")
            self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.refresh()

        # ---------- small helpers
        @staticmethod
        def _tint(m):
            r, g, b = (int(255 - 0.82 * (255 - c * 255)) for c in to_rgb(MODE_COLORS[m]))     # light tint
            return f"#{r:02x}{g:02x}{b:02x}"

        def _note(self, msg):
            self.app.status.config(text=msg)

        def _selected(self):
            sel = self.tree.selection()
            return int(sel[0]) if sel else None

        def _read_editor(self, letter=None):
            """-> [mode, steps] from the editor fields (ValueError with a readable message)."""
            letter = letter or self.mode_var.get()[0]
            try:
                v = float(self.dur_var.get())
            except ValueError:
                raise ValueError("Duration must be a number.")
            n = int(round(v / DT)) if self.unit_var.get() == "seconds" else int(round(v))
            if n < 1:
                raise ValueError("Duration is shorter than one step (0.1 s).")
            return [letter, n]

        def _commit(self, segs, select=None):
            if sum(n for _, n in segs) > MAX_STEPS:
                messagebox.showerror("Trajectory too long", f"Maximum is {MAX_STEPS} steps ({MAX_STEPS * DT:g} s).")
                return False
            self.segs = segs
            self.refresh(select)
            self._sync_app()
            return True

        def _sync_app(self):
            """Builder -> left-panel schedule text; the builder always wins over 'random'."""
            self.app.sched.set(schedule_to_text(self.segs))
            self.app.rand.set(False)

        # ---------- editing actions
        def add(self, letter=None):
            try:
                seg = self._read_editor(letter)
            except ValueError as e:
                messagebox.showerror("Segment", str(e))
                return
            segs = [list(x) for x in self.segs] + [seg]
            self._commit(segs, select=len(segs) - 1)

        def insert(self):
            try:
                seg = self._read_editor()
            except ValueError as e:
                messagebox.showerror("Segment", str(e))
                return
            i = self._selected()
            i = len(self.segs) if i is None else i
            segs = [list(x) for x in self.segs]
            segs.insert(i, seg)
            self._commit(segs, select=i)

        def update_sel(self):
            i = self._selected()
            if i is None:
                self._note("Select a segment in the list first.")
                return
            try:
                seg = self._read_editor()
            except ValueError as e:
                messagebox.showerror("Segment", str(e))
                return
            segs = [list(x) for x in self.segs]
            segs[i] = seg
            self._commit(segs, select=i)

        def duplicate(self):
            i = self._selected()
            if i is None:
                self._note("Select a segment in the list first.")
                return
            segs = [list(x) for x in self.segs]
            segs.insert(i + 1, list(segs[i]))
            self._commit(segs, select=i + 1)

        def delete(self):
            i = self._selected()
            if i is None:
                self._note("Select a segment in the list first.")
                return
            segs = [list(x) for x in self.segs]
            del segs[i]
            self._commit(segs, select=min(i, len(segs) - 1) if segs else None)

        def clear(self):
            self._commit([])

        def move(self, d):
            i = self._selected()
            if i is None or not 0 <= i + d < len(self.segs):
                return
            segs = [list(x) for x in self.segs]
            segs[i], segs[i + d] = segs[i + d], segs[i]
            self._commit(segs, select=i + d)

        # ---------- loading / saving
        def load_text(self, text, quiet=False):
            """Schedule text -> builder (also used by the preset combobox and the left-panel entry)."""
            try:
                sched = parse_schedule(text)
            except ValueError as e:
                if not quiet:
                    messagebox.showerror("Schedule", str(e))
                self._note(f"Schedule not applied: {e}")
                return False
            new = [[m, n] for m, n in sched]
            if new != self.segs:
                self.segs = new
                self.refresh()
            self.app.sched.set(schedule_to_text(self.segs))
            return True

        def load_random(self):
            try:
                n, seed = int(self.app.rsteps.get()), int(self.app.seed.get())
                if not 10 <= n <= MAX_STEPS:
                    raise ValueError(f"Random length must be 10..{MAX_STEPS} steps (set it in the Trajectory panel).")
            except ValueError as e:
                messagebox.showerror("Random sequence", str(e))
                return
            modes = random_modes(n, seed)
            self._commit([[MODES[m], e - s] for s, e, m in segments_from_modes(modes)])

        def save_file(self):
            path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Schedule", "*.txt")])
            if path:
                with open(path, "w") as f:
                    f.write(schedule_to_text(self.segs) + "\n")
                self._note(f"Trajectory saved: {path}")

        def load_file(self):
            path = filedialog.askopenfilename(filetypes=[("Schedule", "*.txt"), ("All files", "*.*")])
            if path:
                with open(path) as f:
                    self.load_text(f.read())

        # ---------- view
        def _on_select(self, _event=None):
            i = self._selected()
            if i is None or self._loading:
                return
            m, n = self.segs[i]
            self.mode_var.set(self.MODE_CHOICES[MODES.index(m)])
            self.unit_var.set("steps")
            self.dur_var.set(str(n))

        def refresh(self, select=None):
            self._loading = True
            self.tree.delete(*self.tree.get_children())
            t = 0
            for k, (m, n) in enumerate(self.segs):
                self.tree.insert("", "end", iid=str(k), tags=(m,),
                                 values=(k + 1, f"{m} {MODE_NAMES[m]}", n, f"{n * DT:g}", f"{t * DT:g}"))
                t += n
            if select is not None and 0 <= select < len(self.segs):
                self.tree.selection_set(str(select))
                self.tree.see(str(select))
            self._loading = False
            if self.segs:
                nsw = len(segments_from_modes(schedule_to_modes(self.segs))) - 1
                self.info_var.set(f"{len(self.segs)} segments  |  {t} steps = {t * DT:.1f} s  |  {nsw} mode switches")
            else:
                self.info_var.set("Empty - add at least one segment.")
            self.redraw()

        def redraw(self):
            try:
                x0 = parse_x0(self.app.x0s.get())
            except ValueError:
                x0 = X0.copy()
            plot_traj_preview(self.fig, [tuple(x) for x in self.segs], x0)
            self.canvas.draw_idle()

        def run(self):
            if not self.segs:
                messagebox.showerror("Trajectory", "Add at least one segment first.")
                return
            self.app.run_from_builder()

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Switching Kalman Filter - Quadcopter Lab")
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            root.geometry(f"{min(1400, sw - 40)}x{min(880, sh - 90)}")
            root.minsize(900, 380)
            self.res = None
            self.anim = None
            self.frame = 0
            self.T = 160
            self.playing = False
            self._guard = False
            self.after_id = None
            ttk.Style().configure("Treeview", rowheight=20)

            self.ctrl_scroll = ScrollFrame(root, fit_width=True)       # left panel scrolls on small screens
            self.ctrl_scroll.pack(side="left", fill="y")
            ctrl = ttk.Frame(self.ctrl_scroll.inner, padding=8)
            ctrl.pack(fill="both", expand=True)
            main = ttk.Frame(root)
            main.pack(side="right", fill="both", expand=True)

            self.seed = tk.StringVar(value="42")
            self.nexp = tk.DoubleVar(value=0.0)       # sensor noise k = 2**nexp
            self.aexp = tk.DoubleVar(value=0.0)       # assumed noise
            self.match = tk.BooleanVar(value=True)
            self.kfsel = tk.StringVar(value=KF_MODEL_LABELS[0])
            self.nmc = tk.StringVar(value="20")
            self.preset = tk.StringVar(value=list(PRESETS)[0])
            self.sched = tk.StringVar(value=DEFAULT_SCHEDULE_TEXT)
            self.rand = tk.BooleanVar(value=False)
            self.rsteps = tk.StringVar(value="160")
            self.x0s = tk.StringVar(value="0,0,2")

            ttk.Label(ctrl, text="Quadcopter SKF Lab", font=("", 12, "bold")).pack(anchor="w")
            top = ttk.Frame(ctrl)
            top.pack(fill="x", pady=6)
            ttk.Label(top, text="Seed").pack(side="left")
            ttk.Entry(top, textvariable=self.seed, width=7).pack(side="left", padx=4)
            ttk.Button(top, text="Run experiment", command=self.run).pack(side="left", fill="x", expand=True)

            cn = ttk.Notebook(ctrl)
            cn.pack(fill="x")
            t1, t2, t3 = (ttk.Frame(cn, padding=6) for _ in range(3))
            cn.add(t1, text="Noise / filters")
            cn.add(t2, text="Trajectory")
            cn.add(t3, text="Sweep / export")

            # ---- noise / filters
            ttk.Label(t1, text="Sensor noise knob (true R x k)").pack(anchor="w")
            self.nlab = ttk.Label(t1, text="k = 1.00")
            self.nlab.pack(anchor="w")
            self.nscale = tk.Scale(t1, from_=-2, to=3, resolution=0.05, orient="horizontal", length=220,
                                   variable=self.nexp, showvalue=False, command=self._nlabel)
            self.nscale.pack(anchor="w")
            self.nscale.bind("<ButtonRelease-1>", lambda e: self.run())
            ttk.Label(t1, text="0.25x ... 8x (log scale); hits KF and SKF", foreground="gray40").pack(anchor="w")
            ttk.Checkbutton(t1, text="Filters know the true noise", variable=self.match,
                            command=self._match_changed).pack(anchor="w", pady=(10, 0))
            self.alab = ttk.Label(t1, text="filters assume R x 1.00")
            self.alab.pack(anchor="w")
            self.ascale = tk.Scale(t1, from_=-2, to=3, resolution=0.05, orient="horizontal", length=220,
                                   variable=self.aexp, showvalue=False, command=self._alabel, state="disabled")
            self.ascale.pack(anchor="w")
            self.ascale.bind("<ButtonRelease-1>", lambda e: self.run())
            ttk.Label(t1, text="Ordinary KF model (plotted)").pack(anchor="w", pady=(10, 0))
            cb = ttk.Combobox(t1, textvariable=self.kfsel, values=KF_MODEL_LABELS, width=24, state="readonly")
            cb.pack(anchor="w")
            cb.bind("<<ComboboxSelected>>", lambda e: self.run())

            # ---- trajectory
            ttk.Label(t2, text="Preset").pack(anchor="w")
            pc = ttk.Combobox(t2, textvariable=self.preset, values=list(PRESETS), width=26, state="readonly")
            pc.pack(anchor="w")
            pc.bind("<<ComboboxSelected>>",
                    lambda e: (self.sched.set(PRESETS[self.preset.get()]),
                               self.builder.load_text(self.sched.get(), quiet=True)))
            ttk.Label(t2, text="Mode schedule  (MODE:steps, ...)").pack(anchor="w", pady=(8, 0))
            se = ttk.Entry(t2, textvariable=self.sched, width=34)
            se.pack(anchor="w")
            se.bind("<Return>", lambda e: self.builder.load_text(self.sched.get(), quiet=True))
            se.bind("<FocusOut>", lambda e: self.builder.load_text(self.sched.get(), quiet=True))
            ttk.Label(t2, text="H=Hover F=Forward T=Turn C=Climb\n1 step = 0.1 s;  F:4s = 40 steps",
                      foreground="gray40").pack(anchor="w")
            ttk.Separator(t2).pack(fill="x", pady=8)
            ttk.Checkbutton(t2, text="Random trajectory (Markov chain)", variable=self.rand).pack(anchor="w")
            rf = ttk.Frame(t2)
            rf.pack(anchor="w")
            ttk.Label(rf, text="steps").pack(side="left")
            ttk.Entry(rf, textvariable=self.rsteps, width=7).pack(side="left", padx=4)
            ttk.Label(rf, text="(new path for every seed)", foreground="gray40").pack(side="left")
            ttk.Separator(t2).pack(fill="x", pady=8)
            ttk.Label(t2, text="Initial position x,y,z [m]").pack(anchor="w")
            xe = ttk.Entry(t2, textvariable=self.x0s, width=14)
            xe.pack(anchor="w")
            xe.bind("<Return>", lambda e: self.builder.redraw())
            xe.bind("<FocusOut>", lambda e: self.builder.redraw())
            ttk.Button(t2, text="Apply trajectory & run", command=self.run).pack(fill="x", pady=(12, 0))
            ttk.Button(t2, text="Open trajectory builder  >", command=lambda: self.nb.select(self.builder)
                       ).pack(fill="x", pady=(6, 0))

            # ---- sweep / export
            ttk.Label(t3, text="Monte-Carlo runs per scale").pack(anchor="w")
            ttk.Entry(t3, textvariable=self.nmc, width=8).pack(anchor="w")
            ttk.Button(t3, text="Run sweep (R, 2R, 4R, 8R)", command=self.sweep).pack(fill="x", pady=(6, 14))
            ttk.Button(t3, text="Save all figures...", command=self.save).pack(fill="x")
            ttk.Button(t3, text="Save animation GIF...", command=self.save_gif).pack(fill="x", pady=4)
            ttk.Button(t3, text="Export metrics CSV...", command=self.save_csv).pack(fill="x")

            self.status = ttk.Label(ctrl, text="Ready", wraplength=240, foreground="gray30")
            self.status.pack(anchor="w", pady=10)

            self.nb = ttk.Notebook(main)
            self.nb.pack(fill="both", expand=True)
            self.figs, self.canvases = {}, {}

            # ---- Animation tab
            af = ttk.Frame(self.nb)
            self.nb.add(af, text="Animation")
            self.anim_tab = af
            self.builder = TrajBuilder(self.nb, self)
            self.nb.add(self.builder, text="Trajectory builder")
            bar = ttk.Frame(af)
            bar.pack(side="bottom", fill="x", pady=4)
            self.playbtn = ttk.Button(bar, text="Play", width=7, command=self.toggle_play)
            self.playbtn.pack(side="left", padx=4)
            ttk.Button(bar, text="Reset", width=7, command=self.reset_anim).pack(side="left")
            ttk.Label(bar, text="  speed").pack(side="left")
            self.speed = tk.StringVar(value="1x")
            sp = ttk.Combobox(bar, textvariable=self.speed, values=["0.25x", "0.5x", "1x", "2x", "4x"],
                              width=5, state="readonly")
            sp.pack(side="left", padx=4)
            sp.bind("<<ComboboxSelected>>", lambda e: self._reanchor())
            self.vk, self.vs, self.vm = tk.BooleanVar(value=True), tk.BooleanVar(value=True), tk.BooleanVar(value=True)
            for txt, var in (("KF", self.vk), ("SKF", self.vs), ("measurements", self.vm)):
                ttk.Checkbutton(bar, text=txt, variable=var, command=self.apply_vis).pack(side="left", padx=4)
            self.tscale = tk.Scale(bar, from_=0, to=159, orient="horizontal", showvalue=False, command=self._scrub)
            self.tscale.pack(side="left", fill="x", expand=True, padx=8)
            fig = Figure(figsize=(11, 6.8), constrained_layout=True)
            cv = FigureCanvasTkAgg(fig, master=af)
            cv.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.figs["Animation"], self.canvases["Animation"] = fig, cv

            for name in ["Position", "Hidden states", "Mode inference"]:
                self._plot_tab(name)

            # ---- Metrics tab
            msf = ScrollFrame(self.nb)
            self.nb.add(msf, text="Metrics")
            mt = msf.inner
            self.trees = {}
            cols = ("state", "unit", "sd", "kfH", "kfF", "kfT", "kfC", "skf")
            for kind, title in (("rmse", "RMSE per state  (lower is better, * = best filter for that state)"),
                                ("acc", "Accuracy per state [%]  =  100 x max(0, 1 - RMSE / std of true state)")):
                ttk.Label(mt, text=title, font=("", 10, "bold")).pack(anchor="w", padx=10, pady=(8, 0))
                tr = ttk.Treeview(mt, columns=cols, show="headings", height=13 if kind == "acc" else 12)
                for c, h, w in zip(cols, ["State", "Unit", "std(true)", "KF-H", "KF-F", "KF-T", "KF-C", "SKF"],
                                   [70, 60, 90, 100, 100, 100, 100, 100]):
                    tr.heading(c, text=h)
                    tr.column(c, width=w, anchor="center")
                tr.pack(fill="x", padx=10, pady=2)
                self.trees[kind] = tr
            self.summary = ttk.Label(mt, text="", font=("Courier", 10), justify="left")
            self.summary.pack(anchor="w", padx=12, pady=6)

            st = ttk.Frame(self.nb)
            self.nb.add(st, text="Sensor sweep")
            self.sweep_tab = st
            sbox = ttk.Frame(st)
            sbox.pack(side="bottom", fill="x")
            self.sweep_text = tk.Text(sbox, height=8, font=("Courier", 10))
            sb = ttk.Scrollbar(sbox, orient="vertical", command=self.sweep_text.yview)
            self.sweep_text.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            self.sweep_text.pack(side="left", fill="x", expand=True)
            self.sweep_text._own_scroll = True
            fig = Figure(figsize=(10, 4.5), constrained_layout=True)
            cv = FigureCanvasTkAgg(fig, master=st)
            NavigationToolbar2Tk(cv, st).pack(side="bottom", fill="x")
            cv.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.figs["Sweep"], self.canvases["Sweep"] = fig, cv

            self.run()

        # ---------- helpers
        def _plot_tab(self, name):
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=name)
            fig = Figure(figsize=(10, 7), constrained_layout=True)
            cv = FigureCanvasTkAgg(fig, master=fr)
            NavigationToolbar2Tk(cv, fr).pack(side="bottom", fill="x")
            cv.get_tk_widget().pack(side="top", fill="both", expand=True)
            self.figs[name], self.canvases[name] = fig, cv

        def _nlabel(self, *_):
            self.nlab.config(text=f"k = {2 ** self.nexp.get():.2f}")

        def _alabel(self, *_):
            self.alab.config(text=f"filters assume R x {2 ** self.aexp.get():.2f}")

        def _match_changed(self):
            self.ascale.config(state="disabled" if self.match.get() else "normal")
            self.run()

        def _busy(self, msg):
            self.status.config(text=msg)
            self.root.config(cursor="watch")
            self.root.update_idletasks()

        def _idle(self, msg):
            self.status.config(text=msg)
            self.root.config(cursor="")

        def _params(self):
            try:
                p = dict(seed=int(self.seed.get()), nmc=int(self.nmc.get()))
            except ValueError:
                messagebox.showerror("Input error", "Seed and runs must be integers.")
                return None
            p["k"] = 2 ** self.nexp.get()
            p["ra"] = None if self.match.get() else 2 ** self.aexp.get()
            p["kfm"] = KF_MODEL_LABELS.index(self.kfsel.get())
            try:
                p["x0"] = parse_x0(self.x0s.get())
                if self.rand.get():
                    n = int(self.rsteps.get())
                    if not 10 <= n <= MAX_STEPS:
                        raise ValueError(f"Random trajectory length must be 10..{MAX_STEPS} steps.")
                    p["traj"] = dict(kind="random", n=n)
                else:
                    p["traj"] = dict(kind="schedule", schedule=parse_schedule(self.sched.get()))
            except ValueError as e:
                messagebox.showerror("Trajectory error", str(e))
                return None
            return p

        # ---------- animation control
        def toggle_play(self):
            self.pause() if self.playing else self.play()

        def play(self):
            if self.anim is None:
                return
            if self.frame >= self.T - 1:
                self.frame = 0
            self.playing = True
            self.playbtn.config(text="Pause")
            self._reanchor()
            self._tick()

        def pause(self):
            self.playing = False
            self.playbtn.config(text="Play")
            if self.after_id is not None:
                self.root.after_cancel(self.after_id)
                self.after_id = None

        def reset_anim(self):
            self.pause()
            self.show_frame(0)

        def _reanchor(self):
            self._t0, self._i0 = time.perf_counter(), self.frame

        def _tick(self):
            if not self.playing:
                return
            sp = float(self.speed.get().rstrip("x"))
            i = self._i0 + int((time.perf_counter() - self._t0) * sp / DT)
            if i >= self.T - 1:
                self.show_frame(self.T - 1)
                self.pause()
                return
            if i != self.frame:
                self.show_frame(i)
            self.after_id = self.root.after(25, self._tick)

        def show_frame(self, i):
            self.frame = int(i)
            self.anim.draw_frame(self.frame)
            self.canvases["Animation"].draw_idle()
            self._guard = True
            self.tscale.set(self.frame)
            self._guard = False

        def _scrub(self, v):
            if self._guard or self.anim is None:
                return
            self.show_frame(int(float(v)))
            if self.playing:
                self._reanchor()

        def apply_vis(self):
            if self.anim:
                self.anim.set_visibility(self.vk.get(), self.vs.get(), self.vm.get())
                self.canvases["Animation"].draw_idle()

        # ---------- actions
        def run(self):
            p = self._params()
            if p is None:
                return
            self.pause()
            self._busy("Running...")
            self.res = res = run_experiment(p["seed"], p["k"], p["kfm"], p["ra"], p["traj"], p["x0"])
            self.T = res["T"]
            self.tscale.config(to=self.T - 1)
            plot_positions(self.figs["Position"], res)
            plot_hidden(self.figs["Hidden states"], res)
            plot_modes(self.figs["Mode inference"], res)
            for n in ["Position", "Hidden states", "Mode inference"]:
                self.canvases[n].draw()
            self.anim = Animator(self.figs["Animation"], res)
            self.apply_vis()
            self.show_frame(0)
            self._fill_metrics(res)
            self._idle(f"Done: {res['T']} steps, seed {p['seed']}, R x {p['k']:.2f}")

        def run_from_builder(self):
            self.rand.set(False)
            self.sched.set(schedule_to_text(self.builder.segs))
            self.run()
            self.nb.select(self.anim_tab)

        def _fill_metrics(self, res):
            for kind, tr in self.trees.items():
                tr.delete(*tr.get_children())
                f = (lambda x: f"{x:.4f}") if kind == "rmse" else (lambda x: f"{x:.1f}")
                for st, un, sd, v, b in metric_rows(res, kind):
                    cells = [f(x) + (" *" if j == b else "") for j, x in enumerate(v)]
                    tr.insert("", "end", values=(st, un, f"{sd:.4f}", *cells))
                if kind == "acc":
                    M = np.vstack([res["acc_kf_all"], res["acc_skf"][None, :]]).mean(axis=1)
                    tr.insert("", "end", values=("MEAN", "", "", *[f"{x:.1f}" for x in M]))
            self.summary.config(text=summary_text(res))

        def sweep(self):
            p = self._params()
            if p is None:
                return
            self._busy("Running sweep...")
            rows = run_sweep((1, 2, 4, 8), p["nmc"], p["seed"], p["kfm"], p["traj"], p["x0"])
            plot_sweep(self.figs["Sweep"], rows)
            self.canvases["Sweep"].draw()
            self.sweep_text.delete("1.0", "end")
            self.sweep_text.insert("end", f"KF model: {KF_MODEL_LABELS[p['kfm']]}\n" + sweep_table_text(rows))
            self.nb.select(self.sweep_tab)
            self._idle(f"Sweep done ({p['nmc']} runs/scale)")

        def save(self):
            d = filedialog.askdirectory(title="Save figures to...")
            if not d:
                return
            for name, fig in self.figs.items():
                fig.savefig(os.path.join(d, name.lower().replace(" ", "_") + ".png"), dpi=150)
            self.status.config(text=f"Saved to {d}")

        def save_csv(self):
            if self.res is None:
                return
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if path:
                metrics_csv(self.res, path)
                self.status.config(text=f"Metrics saved: {path}")

        def save_gif(self):
            if self.res is None:
                return
            path = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")])
            if not path:
                return
            self._busy("Rendering GIF (takes ~30-60 s)...")
            try:
                save_gif(self.res, path)
                self._idle(f"GIF saved: {path}")
            except Exception as e:                      # noqa: BLE001
                self._idle("GIF failed")
                messagebox.showerror("GIF export", str(e))

    root = tk.Tk()
    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        root.bind_all(seq, _on_wheel)
    App(root)
    root.mainloop()


# ----------------------------------------------------------------------------
# 10. Entry point
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nogui", action="store_true", help="run headless, print metrics, save PNGs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rscale", type=float, default=1.0, help="true sensor noise multiplier k (R x k)")
    ap.add_argument("--rassumed", type=float, default=None, help="R multiplier the filters assume (default = rscale)")
    ap.add_argument("--kf", type=int, default=0, choices=[0, 1, 2, 3], help="plotted ordinary KF: 0=H 1=F 2=T 3=C")
    ap.add_argument("--traj", default=None, help='custom schedule, e.g. "H:20,F:4s,T:30,C:30"')
    ap.add_argument("--random", type=int, default=None, help="random Markov trajectory with this many steps")
    ap.add_argument("--x0", default=None, help='initial position "x,y,z" (default 0,0,2)')
    ap.add_argument("--sweep", action="store_true", help="also run the R/2R/4R/8R sweep")
    ap.add_argument("--runs", type=int, default=20, help="Monte-Carlo runs per scale for the sweep")
    ap.add_argument("--gif", default=None, help="also render the animation to this .gif path")
    ap.add_argument("--csv", default=None, help="export the metric tables to this .csv path")
    ap.add_argument("--out", default="skf_figs")
    a = ap.parse_args()

    if not a.nogui:
        launch_gui()
        return

    traj = None
    try:
        if a.random:
            traj = dict(kind="random", n=a.random)
        elif a.traj:
            traj = dict(kind="schedule", schedule=parse_schedule(a.traj))
        x0 = parse_x0(a.x0) if a.x0 else None
    except ValueError as e:
        ap.error(str(e))

    os.makedirs(a.out, exist_ok=True)
    res = run_experiment(a.seed, a.rscale, a.kf, a.rassumed, traj, x0)
    print(metrics_table_text(res, "rmse"))
    print()
    print(metrics_table_text(res, "acc"))
    print()
    print(summary_text(res))
    for name, fn in [("position", plot_positions), ("hidden", plot_hidden), ("modes", plot_modes)]:
        fig = Figure(figsize=(10, 7), constrained_layout=True)
        fn(fig, res)
        fig.savefig(os.path.join(a.out, f"{name}.png"), dpi=130)
    fig = Figure(figsize=(10, 7), constrained_layout=True)
    plot_traj_preview(fig, [(MODES[m], e - s) for s, e, m in res["segs"]], res["x0"])
    fig.savefig(os.path.join(a.out, "trajectory_preview.png"), dpi=130)
    fig = Figure(figsize=(11, 6.5), constrained_layout=True)
    Animator(fig, res).draw_frame(min(100, res["T"] - 1))
    fig.savefig(os.path.join(a.out, "animation_frame.png"), dpi=110)
    if a.csv:
        metrics_csv(res, a.csv)
        print(f"Metrics CSV: {a.csv}")
    if a.gif:
        save_gif(res, a.gif)
        print(f"GIF saved: {a.gif}")
    if a.sweep:
        rows = run_sweep((1, 2, 4, 8), a.runs, a.seed, a.kf, traj, x0)
        print()
        print(sweep_table_text(rows))
        fig = Figure(figsize=(12, 4.5), constrained_layout=True)
        plot_sweep(fig, rows)
        fig.savefig(os.path.join(a.out, "sweep.png"), dpi=130)
    print(f"\nFigures saved in ./{a.out}/")


if __name__ == "__main__":
    main()