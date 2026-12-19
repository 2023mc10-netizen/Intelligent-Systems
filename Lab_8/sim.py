"""Kinematic quadcopter flight simulator (teaching model, no dynamics).

Generates complete flights made of randomly ordered STRAIGHT (0) and
GENTLE TURN (1) segments, following the experiment specification.
"""
import numpy as np
import pandas as pd

G = 9.81
STATE = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]

CFG = dict(
    n_flights=50, dt=0.1, T=(30.0, 45.0), seg_n=(4, 7), seg_dur=(3.0, 8.0),
    vh=(2.0, 5.0), omega_straight=0.02, omega_turn=(0.05, 0.20),
    vz_max=0.05,              # same near-zero vz distribution in both classes
    alt=(2.0, 8.0), xy=(-50.0, 50.0), ramp=(0.5, 1.0), exclude=0.5,
    # measurement-noise std (position, velocity, attitude, rates) at level 1.0
    noise=dict(pos=0.05, vel=0.05, att=0.002, rate=0.005),
)


def _durations(rng, T, n, lo, hi):
    """n durations in [lo,hi] summing exactly to T (always feasible), shuffled."""
    rem, d = T, []
    for i in range(n):
        left = n - i - 1
        a = max(lo, rem - left * hi)
        b = min(hi, rem - left * lo)
        di = rng.uniform(a, b) if left else rem
        d.append(di)
        rem -= di
    d = np.array(d)
    rng.shuffle(d)
    return d


def simulate_flight(rng, cfg=CFG, noise_level=0.0):
    dt = cfg["dt"]
    T = rng.uniform(*cfg["T"])
    T = round(T / dt) * dt
    lo, hi = cfg["seg_dur"]
    feas = [n for n in range(cfg["seg_n"][0], cfg["seg_n"][1] + 1) if n * lo <= T <= n * hi]
    n = int(rng.choice(feas))
    dur = _durations(rng, T, n, lo, hi)
    while True:                                   # both modes in every flight
        modes = rng.integers(0, 2, n)
        if 0 < modes.sum() < n:
            break
    edges = np.concatenate([[0.0], np.cumsum(dur)])
    edges[-1] = T

    om = np.where(modes == 0,
                  rng.uniform(-cfg["omega_straight"], cfg["omega_straight"], n),
                  rng.choice([-1, 1], n) * rng.uniform(*cfg["omega_turn"], n))
    vh_seg = rng.uniform(*cfg["vh"], n)           # independent of class
    vz_seg = rng.uniform(-cfg["vz_max"], cfg["vz_max"], n)  # independent of class
    ramp = rng.uniform(*cfg["ramp"], n + 1)       # ramp at boundary i (between i-1, i)

    def profile(vals, t):
        kt, kv = [], []
        for i in range(n):
            s = edges[i] + (ramp[i] / 2 if i > 0 else 0.0)
            e = edges[i + 1] - (ramp[i + 1] / 2 if i < n - 1 else 0.0)
            kt += [s, e]
            kv += [vals[i], vals[i]]
        return np.interp(t, kt, kv)

    N = int(round(T / dt)) + 1
    t = np.arange(N) * dt
    seg = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n - 1)
    omega, vh, vz = profile(om, t), profile(vh_seg, t), profile(vz_seg, t)
    label = modes[seg]

    psi0 = rng.uniform(-np.pi, np.pi)
    psi_u = psi0 + np.concatenate([[0.0], np.cumsum(omega[:-1]) * dt])   # unwrapped heading
    vx, vy = vh * np.cos(psi_u), vh * np.sin(psi_u)
    x0, y0 = rng.uniform(*cfg["xy"], 2)
    z0 = rng.uniform(*cfg["alt"])
    x = x0 + np.concatenate([[0.0], np.cumsum(vx[:-1]) * dt])
    y = y0 + np.concatenate([[0.0], np.cumsum(vy[:-1]) * dt])
    z = z0 + np.concatenate([[0.0], np.cumsum(vz[:-1]) * dt])
    phi = np.arctan(vh * omega / G)
    theta = np.arctan2(vz, vh)
    p, q, r = np.gradient(phi, dt), np.gradient(theta, dt), np.gradient(psi_u, dt)
    psi = (psi_u + np.pi) % (2 * np.pi) - np.pi

    S = np.column_stack([x, y, z, vx, vy, vz, phi, theta, psi, p, q, r])
    if noise_level > 0:
        nz = cfg["noise"]
        sig = np.array([nz["pos"]] * 3 + [nz["vel"]] * 3 + [nz["att"]] * 3 + [nz["rate"]] * 3)
        S = S + rng.normal(0, 1, S.shape) * sig * noise_level   # labels untouched

    keep = np.ones(N, bool)                        # drop +-0.5 s around each boundary
    for b in edges[1:-1]:
        keep &= np.abs(t - b) >= cfg["exclude"]
    return S, label, keep, t, edges, modes


def generate(seed=42, cfg=CFG, noise_level=0.0):
    rng = np.random.default_rng(seed)
    frames = []
    for fid in range(cfg["n_flights"]):
        S, lab, keep, t, edges, modes = simulate_flight(rng, cfg, noise_level)
        df = pd.DataFrame(S, columns=STATE)
        df["label"], df["keep"], df["flight_id"], df["time"] = lab, keep, fid, t
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
