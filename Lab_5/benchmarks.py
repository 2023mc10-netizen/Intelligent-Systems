#!/usr/bin/env python3
"""
Headless benchmark for anonymous multi-agent grid localization (Lab-4 model).

Model (from the lab notes)
  * Known map, H x W grid, random obstacles (default 25 %), 4-neighbour moves.
  * Truth: every agent follows the shortest path to its own goal.  The commanded
    step is executed w.p. 1-eps_m; otherwise the agent moves to one of the OTHER
    free neighbours (equal prob.).  Moves into obstacles/walls are impossible.
  * Sensor: each agent emits a 4-bit obstacle pattern (N,E,S,W); every bit is
    flipped independently w.p. eps_s.  The K readings per step arrive in random
    order, so the reading -> agent assignment (hypothesis w) is unknown.
  * Filters know the map, eps_s, but NOT start / goal -> uniform prior and an
    action-free random-walk transition (uniform over free neighbours,
    optional p_stay).
  * w is i.i.d. per step and uniform, so it is marginalised exactly:
        P(e | x_1..x_K) = (1/K!) * sum_sigma prod_i P(e_sigma(i) | x_i)

Algorithms
  hmm_filter   exact joint HMM filter over (N_free)^K states
  hmm_smooth   exact fixed-lag smoother (lag L) on the same joint state space
  pf           bootstrap particle filter (systematic resampling, ESS-triggered)
  kalman       linear-Gaussian Kalman filter (moment-matched pseudo-measurements)
  chance       baseline that guesses K random free cells every step (no skill)
  centroid     baseline that always guesses the map centre (what a filter with no information gets)

Estimate per step: the K cells with highest posterior occupancy (label free,
because the agents are anonymous).  Scored against truth with the optimal
one-to-one matching per step (Euclidean distance in cells), plus a track-level
error (estimates linked through time, best global matching to the truth).

Usage
  python bench_hmm.py            (no arguments: opens the control window)
  python bench_hmm.py selftest | limits
  python bench_hmm.py layout     (static PNG/ASCII map of every size x case)
  python bench_hmm.py grid       --trials 5
  python bench_hmm.py particles  --trials 5
  python bench_hmm.py agents     --trials 5
  python bench_hmm.py all
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import itertools
import math
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N, E, S, W
HMM_MAX_K = 4  # exact joint HMM enumerates K! reading assignments
DEFAULT_SIZES = "4x16,10x10,20x20,30x30,50x50,75x75,100x100"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
class Grid:
    def __init__(self, H, W, density, rng):
        # exactly round(density*H*W) obstacles; stray free pockets are swapped with
        # obstacles bordering the main region, so the count stays constant
        n_obs = int(round(density * H * W))
        for _attempt in range(200):
            flat = np.zeros(H * W, bool)
            flat[rng.choice(H * W, n_obs, replace=False)] = True
            obst = flat.reshape(H, W)
            for _ in range(50):
                lab, n = ndimage.label(~obst)
                if n <= 1:
                    break
                sizes = ndimage.sum(~obst, lab, index=np.arange(1, n + 1))
                big = lab == (1 + int(np.argmax(sizes)))
                stray = (~obst) & ~big
                cand = np.argwhere(ndimage.binary_dilation(big) & obst)
                take = cand[rng.permutation(len(cand))[:int(stray.sum())]]
                obst = obst | stray
                obst[take[:, 0], take[:, 1]] = False
            if ndimage.label(~obst)[1] == 1 and obst.sum() == n_obs:
                break
        free = ~obst
        self.H, self.W, self.free = H, W, free
        cells = np.argwhere(free)
        N = len(cells)
        idx = -np.ones((H, W), np.int64)
        idx[free] = np.arange(N)
        pad = np.full((H + 2, W + 2), -1, np.int64)
        pad[1:-1, 1:-1] = idx
        nbr = np.stack([pad[1 + dr + cells[:, 0], 1 + dc + cells[:, 1]]
                        for dr, dc in DIRS], axis=1)
        valid = nbr >= 0
        self.N, self.coords = N, cells
        self.pat = ((~valid) * (1 << np.arange(4))).sum(1).astype(np.int64)
        self.deg = valid.sum(1)
        order = np.argsort(~valid, axis=1, kind="stable")
        self.nbr_c = np.take_along_axis(nbr, order, 1)      # valid first
        rows = np.repeat(np.arange(N), 4)[valid.ravel()]
        self.adj = sp.csr_matrix((np.ones(len(rows)), (rows, nbr[valid])), shape=(N, N))
        self._d = {}
        self._tree = None

    def nearest(self, pts):
        if self._tree is None:
            self._tree = cKDTree(self.coords)
        return self._tree.query(pts)[1]

    def dist(self, src):
        src = int(src)
        d = self._d.get(src)
        if d is None:
            d = dijkstra(self.adj, directed=False, indices=src, unweighted=True)
            if len(self._d) > 48:
                self._d.clear()
            self._d[src] = d
        return d

    def greedy_path(self, s, g):
        dg = self.dist(g)
        path, c = [int(s)], int(s)
        while c != g:
            nb = self.nbr_c[c, :self.deg[c]]
            c = int(nb[np.argmin(dg[nb])])
            path.append(c)
        return path


def emission_lut(eps_s):
    a = np.arange(16)
    d = np.array([[bin(i ^ j).count("1") for j in a] for i in a])
    return (1 - eps_s) ** (4 - d) * eps_s ** d                # [reading, pattern]


def transition_matrix(grid, p_stay, dtype):
    N = grid.N
    valid = grid.nbr_c >= 0
    deg = np.maximum(grid.deg, 1)
    rows = np.repeat(np.arange(N), 4)[valid.ravel()]
    cols = grid.nbr_c[valid]
    data = np.repeat((1 - p_stay) / deg, 4)[valid.ravel()]
    if p_stay > 0:
        rows = np.concatenate([rows, np.arange(N)])
        cols = np.concatenate([cols, np.arange(N)])
        data = np.concatenate([data, np.full(N, p_stay)])
    return sp.csr_matrix((data.astype(dtype), (rows, cols)), shape=(N, N))


# --------------------------------------------------------------------------- #
# Test-case generation
# --------------------------------------------------------------------------- #
def _padded(path, T):
    return np.array(path + [path[-1]] * (T - len(path)))


def _path_stats(grid, pa, pb):
    T = max(len(pa), len(pb))
    A, B = _padded(pa, T), _padded(pb, T)
    man = np.abs(grid.coords[A] - grid.coords[B]).sum(1)
    return len(set(pa) & set(pb)), int((man <= 1).sum()), int(man.min())


def gen_case(grid, case, K, rng):
    """returns starts, goals, case_ok"""
    N, H, W = grid.N, grid.H, grid.W
    minlen = max(4, int(0.4 * (H + W)))
    sep = max(2, int(0.15 * (H + W)))
    man = lambda a, b: int(np.abs(grid.coords[a] - grid.coords[b]).sum())

    def far_pair(ml):
        for _ in range(300):
            s, g = (int(x) for x in rng.integers(N, size=2))
            if grid.dist(g)[s] >= ml:
                return s, g
        return int(rng.integers(N)), int(rng.integers(N))

    if case == "random_pairs" or K != 2:
        pairs = []
        for _ in range(K):
            s, g = far_pair(minlen)
            while g == s:
                s, g = far_pair(minlen)
            pairs.append((s, g))
        return [p[0] for p in pairs], [p[1] for p in pairs], True

    best, best_score = None, -1e9
    for it in range(400):
        ml = minlen if it < 200 else max(3, int(minlen * 0.6))
        if case == 1:                                   # no overlap
            sA, gA = far_pair(ml); sB, gB = far_pair(ml)
            if len({sA, gA, sB, gB}) < 4:
                continue
            shared, meet, mind = _path_stats(grid, grid.greedy_path(sA, gA), grid.greedy_path(sB, gB))
            ok = shared == 0 and mind >= 2
            score = -shared - meet
        elif case == 2:                                 # crossover
            sA, gA = far_pair(ml)
            if sA == gA:
                continue
            pa = grid.greedy_path(sA, gA)
            i = max(1, int(rng.uniform(0.3, 0.7) * (len(pa) - 1)))
            m = pa[i]; dm = grid.dist(m)
            gB = int(rng.integers(N)); dgB = grid.dist(gB)
            cand = np.flatnonzero((np.abs(dm - i) <= 1) & (np.abs(dm + dm[gB] - dgB) < 0.5))
            if cand.size == 0:
                continue
            sB = int(rng.choice(cand))
            if sB == gB or dgB[sB] < ml:
                continue
            shared, meet, mind = _path_stats(grid, pa, grid.greedy_path(sB, gB))
            ok = meet >= 1 and shared >= 1 and man(sA, sB) >= sep and man(gA, gB) >= sep
            score = min(meet, 1) + min(shared, 1)
        else:                                           # case 3: near starts & goals
            sA, gA = far_pair(ml)
            if sA == gA:
                continue
            ds, dg_ = grid.dist(sA), grid.dist(gA)
            cs = np.flatnonzero((ds <= 3) & (np.arange(N) != sA))
            cg = np.flatnonzero((dg_ <= 3) & (np.arange(N) != gA))
            if cs.size == 0 or cg.size == 0:
                continue
            sB, gB = int(rng.choice(cs)), int(rng.choice(cg))
            if sB == gB:
                continue
            shared, meet, mind = _path_stats(grid, grid.greedy_path(sA, gA), grid.greedy_path(sB, gB))
            ok = meet >= 3 and shared >= 3
            score = min(meet, 3) + min(shared, 3)
        if score > best_score:
            best, best_score = ([sA, sB], [gA, gB]), score
        if ok:
            return [sA, sB], [gA, gB], True
    return best[0], best[1], False


def simulate(grid, starts, goals, eps_m, eps_s, rng, motion="shortest"):
    K = len(starts)
    dg = [grid.dist(g) for g in goals]
    nominal = max(int(dg[k][starts[k]]) for k in range(K))
    cap = 4 * nominal + 50
    pos = [int(s) for s in starts]
    traj = [list(pos)]
    if motion == "random_walk":      # no goals: every agent random-walks for as many steps as the route would take
        for _ in range(nominal):
            pos = [int(grid.nbr_c[c, rng.integers(grid.deg[c])]) for c in pos]
            traj.append(list(pos))
        cap = 0
    for _ in range(cap):
        if all(p == g for p, g in zip(pos, goals)):
            break
        for k in range(K):
            c = pos[k]
            if c == goals[k]:
                continue
            nb = grid.nbr_c[c, :grid.deg[c]]
            nxt = nb[np.argmin(dg[k][nb])]
            if grid.deg[c] > 1 and rng.random() < eps_m:
                others = nb[nb != nxt]
                nxt = others[rng.integers(len(others))]
            pos[k] = int(nxt)
        traj.append(list(pos))
    truth = np.array(traj, np.int64)
    reached = True if motion == "random_walk" else all(p == g for p, g in zip(pos, goals))
    T = len(truth)
    bits = (grid.pat[truth][..., None] >> np.arange(4)) & 1
    flip = rng.random(bits.shape) < eps_s
    codes = ((bits ^ flip).astype(np.int64) << np.arange(4)).sum(-1)
    codes = np.take_along_axis(codes, np.argsort(rng.random((T, K)), axis=1), 1)
    return truth, codes, reached


# --------------------------------------------------------------------------- #
# Exact joint HMM (filter + fixed-lag smoother)
# --------------------------------------------------------------------------- #
def _apply(M, A, axis):
    A2 = np.moveaxis(A, axis, 0)
    sh = A2.shape
    return np.moveaxis((M @ A2.reshape(sh[0], -1)).reshape(sh), 0, axis)


def topk(m, K):
    return np.argpartition(-m, K - 1)[:K]


class JointHMM:
    def __init__(self, grid, K, eps_s, p_stay, dtype):
        self.N, self.K, self.dt = grid.N, K, dtype
        P = transition_matrix(grid, p_stay, dtype)
        self.P, self.Pt = P.tocsr(), P.T.tocsr()
        self.lut = emission_lut(eps_s).astype(dtype)
        self.pat = grid.pat
        self.perms = list(itertools.permutations(range(K)))

    def lik(self, codes):
        E = self.lut[codes][:, self.pat]
        L = np.zeros((self.N,) * self.K, self.dt)
        for perm in self.perms:
            term = E[perm[0]]
            for i in range(1, self.K):
                term = np.multiply.outer(term, E[perm[i]])
            L += term
        return L

    def _sweep(self, M, A):
        for ax in range(self.K):
            A = _apply(M, A, ax)
        return np.ascontiguousarray(A)

    def _marg(self, A):
        return A.sum(axis=tuple(range(1, self.K)), dtype=np.float64)

    def _smoothed(self, alpha_k, codes, k, t):
        if t == k:
            return self._marg(alpha_k)
        beta = self._sweep(self.P, self.lik(codes[t]))
        beta /= beta.max()
        for j in range(t - 1, k, -1):
            beta *= self.lik(codes[j])
            beta = self._sweep(self.P, beta)
            beta /= beta.max()
        beta *= alpha_k
        return self._marg(beta)

    def run(self, codes, lag, keep=False):
        T, K, N = len(codes), self.K, self.N
        est_f = np.empty((T, K), np.int64)
        est_s = np.empty((T, K), np.int64) if lag > 0 else None
        mf = np.empty((T, N)) if keep else None
        ms = np.empty((T, N)) if keep and lag > 0 else None
        alphas, t_smooth = {}, 0.0
        A = np.full((N,) * K, 1.0 / N ** K, self.dt)
        for t in range(T):
            if t > 0:
                A = self._sweep(self.Pt, A)
            A *= self.lik(codes[t])
            A /= A.sum(dtype=np.float64)
            m = self._marg(A)
            est_f[t] = topk(m, K)
            if keep:
                mf[t] = m / m.sum()
            if lag > 0:
                alphas[t] = A.copy()
                alphas.pop(t - lag - 1, None)
                if t >= lag:
                    t0 = time.perf_counter()
                    m = self._smoothed(alphas[t - lag], codes, t - lag, t)
                    est_s[t - lag] = topk(m, K)
                    if keep:
                        ms[t - lag] = m / m.sum()
                    t_smooth += time.perf_counter() - t0
        if lag > 0:
            t0 = time.perf_counter()
            for k in range(max(0, T - lag), T):
                m = self._smoothed(alphas[k], codes, k, T - 1)
                est_s[k] = topk(m, K)
                if keep:
                    ms[k] = m / m.sum()
            t_smooth += time.perf_counter() - t0
        return est_f, est_s, t_smooth, mf, ms


# --------------------------------------------------------------------------- #
# Particle filter
# --------------------------------------------------------------------------- #
def permanent_batch(Qt):
    """Qt[j, p, i] = P(reading j | agent i of particle p) -> permanent per particle."""
    K, M, _ = Qt.shape
    cur = {0: np.ones(M)}
    for i in range(K):
        nxt = {}
        for mask, f in cur.items():
            for j in range(K):
                if not (mask >> j) & 1:
                    v = f * Qt[j, :, i]
                    nm = mask | (1 << j)
                    if nm in nxt:
                        nxt[nm] += v
                    else:
                        nxt[nm] = v
        cur = nxt
    return cur[(1 << K) - 1]


def permanent_chunked(Qt):
    K, M, _ = Qt.shape
    ch = max(2000, int(1.0e7 / math.comb(K, K // 2)))
    if M <= ch:
        return permanent_batch(Qt)
    return np.concatenate([permanent_batch(Qt[:, i:i + ch, :]) for i in range(0, M, ch)])


def run_pf(grid, codes, M, eps_s, p_stay, rng, keep=False, ess_frac=0.5):
    T, K = codes.shape
    N = grid.N
    lut = emission_lut(eps_s)
    pos = rng.integers(N, size=(M, K))
    w = np.full(M, 1.0 / M)
    est = np.empty((T, K), np.int64)
    inten = np.empty((T, N)) if keep else None
    for t in range(T):
        if t > 0:
            idx = (rng.random(pos.shape) * grid.deg[pos]).astype(np.int64)
            new = grid.nbr_c[pos, idx]
            pos = np.where(rng.random(pos.shape) < p_stay, pos, new) if p_stay > 0 else new
        E = lut[codes[t]][:, grid.pat]
        w = w * permanent_chunked(E[:, pos])
        s = w.sum()
        if not np.isfinite(s) or s <= 0:
            pos = rng.integers(N, size=(M, K)); w = np.full(M, 1.0 / M)
        else:
            w /= s
        m = np.bincount(pos.ravel(), weights=np.repeat(w, K), minlength=N)
        est[t] = topk(m, K)
        if keep:
            inten[t] = m / m.sum()
        if 1.0 / np.dot(w, w) < ess_frac * M:
            c = np.cumsum(w); c[-1] = 1.0
            sel = np.searchsorted(c, (rng.random() + np.arange(M)) / M)
            pos = pos[np.minimum(sel, M - 1)]
            w = np.full(M, 1.0 / M)
    return est, inten


def kf_update(m, P, z, R):
    """Standard Kalman measurement update with H = I:  K = P (P+R)^-1,  m += K (z-m),  P = (I-K) P."""
    G = P @ np.linalg.inv(P + R)
    return m + G @ (z - m), (np.eye(2) - G) @ P


def run_kalman(grid, codes, eps_s, q):
    """Plain linear-Gaussian Kalman filter, one 2-D state (row, col) per agent.

    State/motion : x_t = x_{t-1} + w,  w ~ N(0, q I)      (F = I; q = 0.5 is the per-axis variance of a unit step)
    Measurement  : z = x + v,  v ~ N(0, R)                (H = I)
    The sensor does NOT output a position (it outputs a 4-bit obstacle pattern), so every reading is converted
    into a Gaussian pseudo-measurement by moment matching: z = mean and R = covariance of all free cells,
    weighted by P(reading | cell).  The readings are anonymous, so reading->agent assignment is done per step by
    global-nearest-neighbour (Hungarian) on the innovation log-likelihood.  Estimate = free cell nearest to m.
    The filter has no knowledge of walls, so it cannot use the map the way the HMM/PF do.
    """
    T, K = codes.shape
    X = grid.coords.astype(float)
    lut = emission_lut(eps_s)
    I2 = np.eye(2)
    m = np.tile(X.mean(0), (K, 1))
    P = np.tile(np.cov(X.T) + 1e-6 * I2, (K, 1, 1))
    est = np.empty((T, K), np.int64)
    for t in range(T):
        if t > 0:
            P = P + q * I2
        z, R = [], []
        for j in range(K):
            w = lut[codes[t, j]][grid.pat]
            w = w / w.sum()
            mu = w @ X
            d = X - mu
            z.append(mu)
            R.append((d * w[:, None]).T @ d + 1e-3 * I2)
        cost = np.empty((K, K))
        for k in range(K):
            for j in range(K):
                S = P[k] + R[j]
                r = z[j] - m[k]
                cost[k, j] = r @ np.linalg.solve(S, r) + np.linalg.slogdet(S)[1]
        rows, cols = linear_sum_assignment(cost)
        for k, j in zip(rows, cols):
            m[k], P[k] = kf_update(m[k], P[k], z[j], R[j])
        est[t] = grid.nearest(m)
    return est


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def evaluate(est, truth, coords):
    T, K = truth.shape
    ce, ct = coords[est].astype(float), coords[truth].astype(float)
    D = np.linalg.norm(ce[:, :, None, :] - ct[:, None, :, :], axis=-1)   # (T, est, true)
    if K == 1:
        d = D[:, :, 0]
    elif K == 2:
        a = np.stack([D[:, 0, 0], D[:, 1, 1]], 1)
        b = np.stack([D[:, 0, 1], D[:, 1, 0]], 1)
        d = np.where((b.sum(1) < a.sum(1))[:, None], b, a)
    else:
        d = np.empty((T, K))
        for t in range(T):
            r, c = linear_sum_assignment(D[t]); d[t] = D[t][r, c]
    # track level: link estimates through time, then best global matching
    tr = est.copy()
    for t in range(1, T):
        C = np.linalg.norm(coords[tr[t - 1]][:, None, :] - ce[t][None, :, :], axis=-1)
        r, c = linear_sum_assignment(C)
        tr[t, r] = est[t, c]
    ctr = coords[tr].astype(float)
    Ct = np.linalg.norm(ctr[:, :, None, :] - ct[:, None, :, :], axis=-1).sum(0)
    r, c = linear_sum_assignment(Ct)
    return dict(mean_err=d.mean(), rmse=math.sqrt((d ** 2).mean()),
                hit_rate=(d == 0).mean(), all_hit=(d == 0).all(1).mean(),
                within1=(d <= 1.0).mean(), track_err=Ct[r, c].sum() / (T * K))


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
FIELDS = ["exp", "H", "W", "cells", "obst_frac", "case", "case_ok", "agents", "trial", "seed", "algo",
          "particles", "lag", "status", "steps", "reached", "dtype", "states",
          "time_s", "time_smooth_s", "mean_err", "rmse", "hit_rate", "all_hit",
          "within1", "track_err", "path_len", "acc_path_pct", "acc_pos_pct",
          "hit_pct", "within1_pct", "all_hit_pct"]


def _srng(cfg, *extra):
    key = [cfg["seed"], cfg["H"], cfg["W"], cfg["case_id"], cfg["K"], cfg["trial"]] + list(extra)
    return np.random.default_rng(np.random.SeedSequence(key))


def run_task(cfg):
    """One instance (map, paths, readings) shared by all algorithms in cfg['algos']."""
    H, W, K = cfg["H"], cfg["W"], cfg["K"]
    case = cfg["case"]
    rng = _srng(cfg)
    grid = Grid(H, W, cfg["density"], rng)
    starts, goals, ok = gen_case(grid, case, K, rng)
    truth, codes, reached = simulate(grid, starts, goals, cfg["eps_m"], cfg["eps_s"], rng, cfg["motion"])
    T = len(truth)
    path_len = max(1.0, float((truth[1:] != truth[:-1]).sum(0).mean()))   # moves actually made per agent
    base = dict(exp=cfg["exp"], H=H, W=W, cells=grid.N,
                obst_frac=round(1 - grid.N / (H * W), 4), case=case, case_ok=int(ok), agents=K,
                trial=cfg["trial"], seed=cfg["seed"], steps=T, reached=int(reached))
    rows = []

    def add(algo, status="ok", est=None, **kw):
        r = dict(base, algo=algo, status=status, **kw)
        if est is not None:
            r.update(evaluate(est, truth, grid.coords))
            r.update(path_len=round(path_len, 3),
                     acc_path_pct=100 * max(0.0, 1 - r["track_err"] / path_len),
                     acc_pos_pct=100 * max(0.0, 1 - r["mean_err"] / path_len),
                     hit_pct=100 * r["hit_rate"], within1_pct=100 * r["within1"],
                     all_hit_pct=100 * r["all_hit"])
        rows.append(r)

    for spec in cfg["algos"]:
        kind = spec[0]
        if kind == "chance":
            est = _srng(cfg, 1).integers(grid.N, size=(T, K))
            add("chance", est=est, time_s=0.0)
        elif kind == "centroid":
            c = int(grid.nearest(grid.coords.mean(0, keepdims=True))[0])
            add("centroid", est=np.full((T, K), c, np.int64), time_s=0.0)
        elif kind == "kalman":
            t0 = time.perf_counter()
            est = run_kalman(grid, codes, cfg["eps_s"], cfg["kalman_q"])
            add("kalman", est=est, time_s=time.perf_counter() - t0)
        elif kind == "pf":
            M = spec[1]
            t0 = time.perf_counter()
            est, _ = run_pf(grid, codes, M, cfg["eps_s"], cfg["p_stay"], _srng(cfg, 2, M))
            add("pf", est=est, particles=M, time_s=time.perf_counter() - t0,
                states=M * K)
        elif kind == "hmm":
            lag = spec[1]
            states = grid.N ** K
            if states > cfg["hmm_cap"] or K > HMM_MAX_K or not cfg["run_hmm"]:
                add("hmm_filter", status="skipped_state_space", states=states)
                if lag > 0:
                    add("hmm_smooth", status="skipped_state_space", states=states, lag=lag)
                continue
            do_smooth = lag > 0 and states <= cfg["smooth_cap"]
            dtype = np.float64 if states <= 4_000_000 else np.float32
            t0 = time.perf_counter()
            hmm = JointHMM(grid, K, cfg["eps_s"], cfg["p_stay"], dtype)
            est_f, est_s, t_sm, _, _ = hmm.run(codes, lag if do_smooth else 0)
            tot = time.perf_counter() - t0
            add("hmm_filter", est=est_f, time_s=tot - t_sm, states=states,
                dtype=np.dtype(dtype).name)
            if lag > 0:
                if do_smooth:
                    add("hmm_smooth", est=est_s, time_s=tot, time_smooth_s=t_sm, lag=lag,
                        states=states, dtype=np.dtype(dtype).name)
                else:
                    add("hmm_smooth", status="skipped_state_space", lag=lag, states=states)
    return rows


def parse_sizes(s):
    return [tuple(int(v) for v in x.lower().split("x")) for x in s.split(",")]


def ints(s):
    return [int(float(x)) for x in s.split(",")]


def build_tasks(args, exp):
    tasks = []
    for (H, W) in parse_sizes(args.sizes):
        if exp == "grid":
            cases, Ks, algos_fn = args.cases.split(","), [2], lambda: (
                [("chance",), ("centroid",), ("pf", args.particles), ("hmm", args.lag)])
        elif exp == "particles":
            cases, Ks, algos_fn = args.cases.split(","), [2], lambda: (
                [("chance",), ("centroid",)] + [("pf", m) for m in ints(args.counts)] + [("hmm", args.lag)])
        else:
            cases, Ks, algos_fn = ["random_pairs"], ints(args.agents), lambda: (
                [("chance",), ("centroid",)] + [("pf", m) for m in ints(args.particles)] + [("hmm", args.lag)])
        for case in cases:
            case = int(case) if case.isdigit() else case
            for K in Ks:
                N_est = int(H * W * (1 - args.density))
                for trial in range(args.trials):
                    heavy = N_est ** K > 4_000_000
                    cfg = dict(exp=exp, H=H, W=W, case=case, K=K, trial=trial,
                               case_id=case if isinstance(case, int) else 0,
                               seed=args.seed, density=args.density, eps_s=args.eps_s,
                               eps_m=args.eps_m, p_stay=args.p_stay, algos=algos_fn(),
                               hmm_cap=args.hmm_cap, smooth_cap=args.smooth_cap, kalman_q=args.kalman_q, motion=args.motion,
                               run_hmm=not args.no_hmm and not (heavy and trial >= args.heavy_trials))
                    if not args.no_kalman:
                        cfg["algos"].insert(2, ("kalman",))
                    cfg["heavy"] = heavy and cfg["run_hmm"] and N_est ** K <= args.hmm_cap
                    tasks.append(cfg)
    return tasks


def run_experiment(args, exp):
    tasks = build_tasks(args, exp)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{exp}_raw.csv")
    light = [t for t in tasks if not t["heavy"]]
    heavy = [t for t in tasks if t["heavy"]]
    print(f"[{exp}] {len(tasks)} instances ({len(heavy)} heavy) -> {path}", flush=True)
    done = 0
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, FIELDS)
        wr.writeheader()
        for group, nw in ((light, args.workers), (heavy, args.heavy_workers)):
            if not group:
                continue
            if nw <= 1:
                it = (run_task(c) for c in group)
                for rows in it:
                    wr.writerows(rows); fh.flush(); done += 1
                    print(f"  {done}/{len(tasks)}", end="\r", flush=True)
            else:
                with ProcessPoolExecutor(nw) as ex:
                    for f in as_completed([ex.submit(run_task, c) for c in group]):
                        wr.writerows(f.result()); fh.flush(); done += 1
                        print(f"  {done}/{len(tasks)}", end="\r", flush=True)
    print()
    summarize(path, os.path.join(args.out, f"{exp}_summary.csv"))


def summarize(raw, out):
    import pandas as pd
    df = pd.read_csv(raw)
    keys = ["H", "W", "cells", "case", "agents", "algo", "particles", "lag"]
    ok = df[df.status == "ok"]
    metrics = ["mean_err", "rmse", "hit_rate", "all_hit", "within1", "track_err", "time_s",
               "path_len", "acc_path_pct", "acc_pos_pct", "hit_pct", "within1_pct", "all_hit_pct"]
    g = ok.groupby(keys, dropna=False)
    s = g[metrics].mean()
    s["mean_err_std"] = g["mean_err"].std()
    s["n"] = g.size()
    s["steps"] = g["steps"].mean()
    s["case_ok_frac"] = g["case_ok"].mean()
    s = s.reset_index()
    skipped = (df[df.status != "ok"].groupby(keys, dropna=False).size()
               .rename("n_skipped").reset_index())
    s["n_skipped"] = 0
    if len(skipped):
        s = s.drop(columns="n_skipped").merge(skipped, on=keys, how="outer")
        s["n_skipped"] = s["n_skipped"].fillna(0).astype(int)
        s["n"] = s["n"].fillna(0).astype(int)
    s = s.sort_values(keys[:5] + ["algo", "particles"]).reset_index(drop=True)
    s.to_csv(out, index=False)
    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_rows", 500,
                           "display.float_format", "{:.3f}".format):
        print(s[["H", "W", "case", "agents", "algo", "particles", "lag", "path_len", "acc_path_pct",
                 "acc_pos_pct", "hit_pct", "mean_err", "time_s", "n", "n_skipped"]].to_string(index=False))
    print(f"summary -> {out}")
    rep = text_report(out)
    with open(out.replace("_summary.csv", "_report.txt"), "w") as fh:
        fh.write(rep + "\n")
    print("\n" + rep)
    xlsx = out.replace("_summary.csv", "_results.xlsx")
    try:
        with pd.ExcelWriter(xlsx) as xw:
            s.to_excel(xw, sheet_name="summary", index=False)
            df.to_excel(xw, sheet_name="raw", index=False)
            pd.DataFrame({"report": rep.split("\n")}).to_excel(xw, sheet_name="report", index=False)
        print(f"excel   -> {xlsx}   (graphs: python plot_results.py --in {os.path.dirname(xlsx) or '.'})")
    except ImportError:
        print("openpyxl not installed (pip install openpyxl) - Excel file skipped; CSV files were written.")


# --------------------------------------------------------------------------- #
# Plain-language performance summary (also shown in the GUI)
# --------------------------------------------------------------------------- #
def text_report(summary_csv):
    import pandas as pd
    df = pd.read_csv(summary_csv)
    ok = df[df["mean_err"].notna()]
    if ok.empty:
        return "No finished runs in " + summary_csv
    if "acc_path_pct" not in ok:
        return "This summary was made by an older version (no path-length accuracy). Re-run the experiment."
    cols = ["mean_err", "acc_path_pct", "acc_pos_pct", "hit_pct", "path_len", "time_s"]
    g = ok.groupby(["H", "W", "agents", "algo", "particles", "lag"], dropna=False)
    A = g[cols].mean().reset_index()
    nmax = int(g["n"].sum().max()) if "n" in ok else 0
    key = ["H", "W", "agents"]
    ref = A[A.algo == "centroid"].set_index(key)[["mean_err", "acc_path_pct"]].rename(
        columns={"mean_err": "cen_err", "acc_path_pct": "cen_acc"})
    cha = A[A.algo == "chance"].set_index(key)[["mean_err", "acc_path_pct"]].rename(
        columns={"mean_err": "cha_err", "acc_path_pct": "cha_acc"})
    A = A[~A.algo.isin(["chance", "centroid"])].join(ref, on=key).join(cha, on=key)
    A["label"] = A.apply(lambda r: r.algo + (f"({int(r.particles):,})" if r.algo == "pf" else
                                             f"(lag {int(r.lag)})" if r.algo == "hmm_smooth" else ""), axis=1)
    A["noskill"] = A.mean_err > 0.97 * A.cen_err
    pc = lambda x: f"{x:.0f}%"
    L = ["PERFORMANCE SUMMARY",
         "Path accuracy = 100% x (1 - path error / path length).  Path error = average distance (cells) between the",
         "estimated and the true path (robots anonymous, best matching); path length = moves each robot really made.",
         "Position accuracy = same with the per-step matched error.  Exact hits = % of steps with the cell exactly right.",
         "Baselines: 'map centre' = always guess the middle of the map, 'chance' = guess random cells.  Because the route",
         "length grows with the map, even the centre guess scores 70-80%: judge a method by 'vs map-centre guess'",
         "(error reduction, + = better, - = worse); a method not clearly above the centre guess has no real skill.", ""]
    ag0 = int(A.agents.min())
    sizes = A[["H", "W"]].drop_duplicates().sort_values(["H", "W"]).values.tolist()

    L.append(f"1) Accuracy per grid size ({ag0} agents, all test cases and trials averaged)")
    for H, W in sizes:
        d = A[(A.H == H) & (A.W == W) & (A.agents == ag0)]
        if d.empty:
            continue
        d = d.sort_values("acc_path_pct", ascending=False)
        r0 = d.iloc[0]
        L.append(f"   {H}x{W}  (route ~{r0.path_len:.0f} moves)   baselines: map centre {pc(r0.cen_acc)}, chance {pc(r0.cha_acc)}")
        for r in d.itertuples():
            L.append(f"        {r.label:<18s} path acc {pc(r.acc_path_pct):>4s}   position acc {pc(r.acc_pos_pct):>4s}   "
                     f"exact hits {pc(r.hit_pct):>4s}   error {r.mean_err:5.1f} cells   vs map-centre guess {100 * (1 - r.mean_err / r.cen_err):+4.0f}%"
                     + ("   [no real skill]" if r.noskill else ""))

    kal = A[A.algo == "kalman"]
    if not kal.empty:
        L.append("")
        L.append("2) Kalman filter (plain linear-Gaussian, readings turned into Gaussian pseudo-measurements)")
        better = kal[~kal.noskill]
        L.append(f"   mean path accuracy {pc(kal.acc_path_pct.mean())} vs {pc(kal.cen_acc.mean())} for guessing the map centre; "
                 f"clearly better than the centre guess in {len(better)} of {len(kal)} settings.")

    pf = A[A.algo == "pf"]
    if pf.groupby(["H", "W", "agents"]).particles.nunique().max() > 1:
        L.append("")
        L.append("3) Particle-count sweep (particle filter path accuracy)")
        for H, W in sizes:
            d = pf[(pf.H == H) & (pf.W == W) & (pf.agents == ag0)].sort_values("particles")
            if len(d) < 2:
                continue
            L.append(f"   {H}x{W}: " + ", ".join(f"{int(r.particles):,} -> {pc(r.acc_path_pct)}" for r in d.itertuples())
                     + f"   (map centre {pc(d.iloc[0].cen_acc)})")
            best = d.acc_path_pct.max()
            knee = d[d.acc_path_pct >= best - 3].iloc[0]
            more = d.acc_path_pct.iloc[-1] - d.acc_path_pct.iloc[-2] >= 3
            L.append(f"        within 3 points of its best from {int(knee.particles):,} particles on" +
                     ("; still improving at the largest count" if more else "; no gain from more particles") +
                     ("; never beats the map-centre guess" if d.noskill.all() else ""))

    if A.agents.nunique() > 1:
        L.append("")
        L.append("4) Number-of-agents sweep (best method's path accuracy)")
        for H, W in sizes:
            d = A[(A.H == H) & (A.W == W)]
            L.append(f"   {H}x{W}: " + ", ".join(f"{k} agents -> {pc(d[d.agents == k].acc_path_pct.max())}"
                                                  for k in sorted(d.agents.unique())))

    hm = ok[ok.algo == "hmm_filter"]
    ran = set(map(tuple, hm[["H", "W", "agents"]].values.tolist()))
    sk = df[df.mean_err.isna() & df.algo.isin(["hmm_filter", "hmm_smooth"])]
    sk = sk[[(r.H, r.W, r.agents) not in ran for r in sk.itertuples()]]
    L.append("")
    L.append("5) Exact HMM limits and run time")
    if not hm.empty:
        big = hm.sort_values("cells").iloc[-1]
        L.append(f"   Exact filter ran up to {int(big.H)}x{int(big.W)} with {int(big.agents)} agents ({big.time_s:.1f} s per run).")
    if not sk.empty:
        L.append("   Not run (joint state space over the cap, or more than 4 agents): " +
                 ", ".join(sorted({f'{int(r.H)}x{int(r.W)}/{int(r.agents)} agents' for r in sk.itertuples()})[:8]))
    tm = A[A.algo.isin(["pf", "hmm_filter", "hmm_smooth", "kalman"])].groupby("algo").time_s.agg(["min", "max"])
    L.append("   Run time per instance (s): " + "; ".join(f"{k} {v['min']:.2f}-{v['max']:.2f}" for k, v in tm.iterrows()))
    L.append("")
    L.append(f"Note: up to {nmax} runs back each number; differences of a few points are within trial noise.")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Parameter limits (lower, upper) -- every CLI value is checked against these
# --------------------------------------------------------------------------- #
LIMITS = {
    "grid side (H and W)": (3, 100),
    "density (obstacle fraction)": (0.0, 0.40),
    "eps_s (sensor bit-flip)": (0.001, 0.45),
    "eps_m (motion noise)": (0.0, 0.75),
    "p_stay (filter model)": (0.0, 0.50),
    "particles M": (100, 100_000),
    "agents K": (2, 12),
    "trials": (1, 200),
    "lag": (0, 20),
    "hmm_cap (joint states)": (1e5, 2e8),
    "smooth_cap (joint states)": (1e5, 1e8),
    "workers": (1, 64),
    "heavy_trials": (0, 200),
    "kalman q (process variance)": (0.01, 5.0),
}
CASES_OK = {"1", "2", "3", "random_pairs"}


def _chk(name, v):
    lo, hi = LIMITS[name]
    if not lo <= v <= hi:
        sys.exit(f"error: {name} = {v} outside allowed range [{lo}, {hi}]")


def validate(a):
    for H, W in parse_sizes(a.sizes):
        _chk("grid side (H and W)", H); _chk("grid side (H and W)", W)
    _chk("density (obstacle fraction)", a.density)
    _chk("eps_s (sensor bit-flip)", a.eps_s); _chk("eps_m (motion noise)", a.eps_m)
    _chk("p_stay (filter model)", a.p_stay)
    _chk("trials", a.trials); _chk("lag", a.lag); _chk("kalman q (process variance)", a.kalman_q)
    _chk("hmm_cap (joint states)", a.hmm_cap); _chk("smooth_cap (joint states)", a.smooth_cap)
    _chk("workers", a.workers); _chk("workers", a.heavy_workers); _chk("heavy_trials", a.heavy_trials)
    for m in ints(a.counts):
        _chk("particles M", m)
    if a.particles:
        for m in ints(str(a.particles)):
            _chk("particles M", m)
    for k in ints(a.agents):
        _chk("agents K", k)
    bad = set(a.cases.split(",")) - CASES_OK
    if bad:
        sys.exit(f"error: unknown case(s) {sorted(bad)}; allowed: {sorted(CASES_OK)}")


def print_limits():
    print(f"{'parameter':32s} {'lower':>10s} {'upper':>12s}")
    for k, (lo, hi) in LIMITS.items():
        print(f"{k:32s} {lo:>10g} {hi:>12g}")


# --------------------------------------------------------------------------- #
# Static layout dump (no animation): one PNG + ASCII map per size and case
# --------------------------------------------------------------------------- #
def run_layout(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for (H, W) in parse_sizes(args.sizes):
        for case in args.cases.split(","):
            case = int(case) if case.isdigit() else case
            cfg = dict(seed=args.seed, H=H, W=W, case_id=case if isinstance(case, int) else 0,
                       K=2, trial=0)
            rng = _srng(cfg)
            grid = Grid(H, W, args.density, rng)
            starts, goals, ok = gen_case(grid, case, 2, rng)
            truth, _, reached = simulate(grid, starts, goals, args.eps_m, args.eps_s, rng)
            tag = f"layout_{H}x{W}_case{case}"
            # ASCII: '#' obstacle, '.' free, a/b start, A/B goal
            ch = np.full((H, W), "#")
            ch[grid.coords[:, 0], grid.coords[:, 1]] = "."
            for k, (s_, g_) in enumerate(zip(starts, goals)):
                ch[tuple(grid.coords[s_])] = "ab"[k]
                ch[tuple(grid.coords[g_])] = "AB"[k]
            with open(os.path.join(args.out, tag + ".txt"), "w") as fh:
                fh.write("\n".join("".join(r) for r in ch) + "\n")
            fig, ax = plt.subplots(figsize=(max(3, W / 8), max(2, H / 8)))
            img = np.ones((H, W)); img[~grid.free] = 0
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            for k, col in enumerate(("tab:red", "tab:blue")):
                p = grid.coords[truth[:, k]]
                ax.plot(p[:, 1], p[:, 0], "-", color=col, lw=1.2, label=f"truth {'AB'[k]}")
                ax.plot(*grid.coords[starts[k]][::-1], "o", color=col)
                ax.plot(*grid.coords[goals[k]][::-1], "*", color=col, ms=11)
            ax.set_title(f"{H}x{W}, case {case}, obstacles {1 - grid.N / (H * W):.1%}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            fig.savefig(os.path.join(args.out, tag + ".png"), dpi=110, bbox_inches="tight")
            plt.close(fig)
            rows.append(dict(H=H, W=W, case=case, obst_frac=round(1 - grid.N / (H * W), 4),
                             free_cells=grid.N, case_ok=int(ok), steps=len(truth),
                             reached=int(reached)))
    with open(os.path.join(args.out, "layout_summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for r in rows:
        print(r)


# --------------------------------------------------------------------------- #
# Small control window (Tkinter).  Runs this same script as a subprocess, so the
# GUI never slows the benchmark down; it only builds the command and shows output.
# --------------------------------------------------------------------------- #
def gui_build_cmd(v):
    """v: dict of GUI values -> argument list for this script (pure, testable)."""
    sizes = list(v["sizes"])
    if v["custom_sizes"].strip():
        sizes += [x.strip() for x in v["custom_sizes"].split(",") if x.strip()]
    cases = [c for c in ("1", "2", "3", "random") if v["cases"].get(c)]
    cmd = [v["exp"], "--sizes", ",".join(sizes) or DEFAULT_SIZES]
    if v["exp"] in ("grid", "particles", "layout") and cases:
        cmd += ["--cases", ",".join(c for c in cases if c != "random") or "1,2,3"]
    for flag in ("trials", "lag", "eps-s", "eps-m", "p-stay", "density", "seed", "hmm-cap",
                 "smooth-cap", "workers", "heavy-trials", "kalman-q", "counts", "agents", "particles", "out"):
        val = str(v[flag]).strip()
        if val:
            cmd += ["--" + flag, val]
    if v["no_hmm"]:
        cmd.append("--no-hmm")
    if not v.get("kalman", True):
        cmd.append("--no-kalman")
    if v.get("motion"):
        cmd += ["--motion", v["motion"]]
    return cmd


def gui_check(cmd):
    """Run the same parsing + limit checks as the CLI; returns an error string or None."""
    import contextlib, io
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            a = make_parser().parse_args(cmd)
            if a.cmd in ("grid", "particles", "agents", "all", "layout"):
                validate(a)
    except SystemExit as e:
        msg = e.code if isinstance(e.code, str) else err.getvalue().strip().splitlines()[-1]
        return str(msg)
    return None


def run_gui():
    import queue
    import subprocess
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk

    root = tk.Tk()
    root.title("Multi-agent localization benchmark")
    st = {"proc": None, "exp": None, "out": "results"}
    q = queue.Queue()

    exp = tk.StringVar(value="grid")
    sizes = {s_: tk.BooleanVar(value=True) for s_ in DEFAULT_SIZES.split(",")}
    custom = tk.StringVar()
    cases = {c: tk.BooleanVar(value=True) for c in ("1", "2", "3")}
    no_hmm = tk.BooleanVar(value=False)
    use_kalman = tk.BooleanVar(value=True)
    motion = tk.StringVar(value="shortest")
    fields = {  # flag -> (label, default, limit key or None)
        "trials": ("Trials per setting", "5", "trials"),
        "particles": ("Particles (grid: one value, agents: list)", "", "particles M"),
        "counts": ("Particle counts (particles exp.)", "1000,3000,10000,30000,100000", "particles M"),
        "agents": ("Agent counts (agents exp.)", "2,3,4,5,6", "agents K"),
        "lag": ("Smoother lag", "5", "lag"),
        "eps-s": ("Sensor noise eps_s", "0.1", "eps_s (sensor bit-flip)"),
        "eps-m": ("Motion noise eps_m", "0.1", "eps_m (motion noise)"),
        "p-stay": ("Filter stay probability", "0.0", "p_stay (filter model)"),
        "density": ("Obstacle density", "0.25", "density (obstacle fraction)"),
        "kalman-q": ("Kalman process variance q", "0.5", "kalman q (process variance)"),
        "seed": ("Seed", "12345", None),
        "hmm-cap": ("Exact-HMM state cap", "25000000", "hmm_cap (joint states)"),
        "smooth-cap": ("Smoother state cap", "3000000", "smooth_cap (joint states)"),
        "workers": ("Parallel workers", str(max(1, (os.cpu_count() or 2) - 1)), "workers"),
        "heavy-trials": ("Trials for huge exact HMM", "2", "heavy_trials"),
        "out": ("Output folder", "results", None),
    }
    vars_ = {k: tk.StringVar(value=d) for k, (_, d, _) in fields.items()}

    holder = ttk.Frame(root); holder.grid(row=0, column=0, sticky="nsew", padx=(8, 0))
    canvas = tk.Canvas(holder, height=380, highlightthickness=0)
    vsb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=vsb.set)
    canvas.pack(side="left", fill="both", expand=True); vsb.pack(side="right", fill="y")
    frm = ttk.Frame(canvas, padding=8)
    win = canvas.create_window((0, 0), window=frm, anchor="nw")

    def _resize(_e=None):
        canvas.configure(scrollregion=canvas.bbox("all"))
        canvas.itemconfigure(win, width=canvas.winfo_width())
    frm.bind("<Configure>", _resize); canvas.bind("<Configure>", _resize)

    def _wheel(e):
        canvas.yview_scroll(-1 if (e.num == 4 or e.delta > 0) else 1, "units")
    def _bind(_e=None):
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            canvas.bind_all(ev, _wheel)
    def _unbind(_e=None):
        for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            canvas.unbind_all(ev)
    holder.bind("<Enter>", _bind); holder.bind("<Leave>", _unbind)
    r = 0
    ttk.Label(frm, text="Experiment").grid(row=r, column=0, sticky="w")
    ttk.Combobox(frm, textvariable=exp, width=14, state="readonly",
                 values=["grid", "particles", "agents", "all", "layout", "selftest", "limits"]
                 ).grid(row=r, column=1, sticky="w"); r += 1
    ttk.Label(frm, text="Grid sizes").grid(row=r, column=0, sticky="nw")
    box = ttk.Frame(frm); box.grid(row=r, column=1, columnspan=2, sticky="w")
    for i, (k, var) in enumerate(sizes.items()):
        ttk.Checkbutton(box, text=k, variable=var).grid(row=i // 4, column=i % 4, sticky="w")
    r += 1
    ttk.Label(frm, text="Extra sizes (e.g. 60x60,80x80)").grid(row=r, column=0, sticky="w")
    ttk.Entry(frm, textvariable=custom, width=26).grid(row=r, column=1, sticky="w")
    ttk.Label(frm, text=f"side {LIMITS['grid side (H and W)'][0]}-{LIMITS['grid side (H and W)'][1]}",
              foreground="gray").grid(row=r, column=2, sticky="w"); r += 1
    ttk.Label(frm, text="Test cases").grid(row=r, column=0, sticky="w")
    cb = ttk.Frame(frm); cb.grid(row=r, column=1, columnspan=2, sticky="w")
    for i, (k, var) in enumerate(cases.items()):
        ttk.Checkbutton(cb, text={"1": "1 no overlap", "2": "2 crossover", "3": "3 near start/goal"}[k],
                        variable=var).grid(row=0, column=i, sticky="w")
    r += 1
    for k, (label, _, lim) in fields.items():
        ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w")
        ttk.Entry(frm, textvariable=vars_[k], width=26).grid(row=r, column=1, sticky="w")
        if lim:
            lo, hi = LIMITS[lim]
            ttk.Label(frm, text=f"{lo:g} - {hi:g}", foreground="gray").grid(row=r, column=2, sticky="w")
        if k == "out":
            ttk.Button(frm, text="Browse", command=lambda: vars_["out"].set(
                filedialog.askdirectory() or vars_["out"].get())).grid(row=r, column=2, sticky="w")
        r += 1
    ttk.Checkbutton(frm, text="Skip exact HMM (particle filter only, much faster)",
                    variable=no_hmm).grid(row=r, column=0, columnspan=3, sticky="w"); r += 1
    ttk.Label(frm, text="Robot motion (truth)").grid(row=r, column=0, sticky="w")
    ttk.Combobox(frm, textvariable=motion, width=14, state="readonly", values=["shortest", "random_walk"]
                 ).grid(row=r, column=1, sticky="w")
    ttk.Label(frm, text="shortest = lab spec (goal-directed); random_walk = matches the filters' model",
              foreground="gray").grid(row=r, column=2, sticky="w"); r += 1
    ttk.Checkbutton(frm, text="Include Kalman filter", variable=use_kalman
                    ).grid(row=r, column=0, columnspan=3, sticky="w"); r += 1
    ttk.Label(frm, text="Terms:  agents (K) = how many robots are tracked at the same time.  chance = baseline that "
                        "guesses K random free cells every step.  centroid = baseline that always guesses the map "
                        "centre.  random_pairs = test case where every robot gets a random start and goal (used when "
                        "there are more than 2 agents).  Path accuracy = 100% x (1 - path error / route length). Anything not clearly better than centroid has no real skill.",
              foreground="gray", wraplength=470, justify="left").grid(row=r, column=0, columnspan=3, sticky="w"); r += 1
    ttk.Label(frm, text="Agent upper bound is 12; particle-filter cost grows ~ K*2^K, so K>=9 with "
                        "100k particles takes minutes per run.", foreground="gray",
              wraplength=470, justify="left").grid(row=r, column=0, columnspan=3, sticky="w"); r += 1

    btns = ttk.Frame(root); btns.grid(row=1, column=0, pady=4, padx=8, sticky="w")   # fixed, not scrolled
    status = tk.StringVar(value="idle")
    nb = ttk.Notebook(root); nb.grid(row=2, column=0, sticky="nsew", padx=8)
    log = scrolledtext.ScrolledText(nb, width=110, height=18, state="disabled")
    summ = scrolledtext.ScrolledText(nb, width=110, height=18, state="disabled", wrap="word")
    nb.add(summ, text="Performance summary"); nb.add(log, text="Log")
    ttk.Label(root, textvariable=status).grid(row=3, column=0, sticky="w", padx=8, pady=(2, 8))
    root.rowconfigure(0, weight=1); root.rowconfigure(2, weight=1); root.columnconfigure(0, weight=1)

    def put(text):
        log.configure(state="normal"); log.insert("end", text); log.see("end")
        log.configure(state="disabled")

    def collect():
        return dict(exp=exp.get(), sizes=[k for k, v in sizes.items() if v.get()],
                    custom_sizes=custom.get(), cases={k: v.get() for k, v in cases.items()},
                    no_hmm=no_hmm.get(), kalman=use_kalman.get(), motion=motion.get(), **{k: v.get() for k, v in vars_.items()})

    def reader(proc):
        for line in iter(proc.stdout.readline, ""):
            q.put(line)
        proc.wait(); q.put(None)

    def start():
        if st["proc"] is not None:
            return
        cmd = gui_build_cmd(collect())
        err = gui_check(cmd)
        if err:
            messagebox.showerror("Invalid setting", err); return
        put("\n$ python bench_hmm.py " + " ".join(cmd) + "\n")
        st["exp"], st["out"] = cmd[0], vars_["out"].get() or "results"
        summ.configure(state="normal"); summ.delete("1.0", "end")
        summ.insert("end", "Running... the summary appears here when the run finishes."); summ.configure(state="disabled")
        launch([sys.executable, "-u", os.path.abspath(__file__)] + cmd)

    def launch(argv):
        kw = {"start_new_session": True} if os.name == "posix" else {}
        st["proc"] = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1, **kw)
        run_btn.state(["disabled"]); graph_btn.state(["disabled"]); stop_btn.state(["!disabled"])
        status.set("running...")
        threading.Thread(target=reader, args=(st["proc"],), daemon=True).start()

    def make_graphs():
        if st["proc"] is not None:
            return
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_results.py")
        if not os.path.exists(script):
            messagebox.showerror("plot_results.py not found", "Put plot_results.py next to bench_hmm.py."); return
        out = vars_["out"].get() or "results"
        put(f"\n$ python plot_results.py --in {out}\n")
        st["exp"] = None
        launch([sys.executable, "-u", script, "--in", out])

    def stop():
        p = st["proc"]
        if p is not None and p.poll() is None:
            try:
                import signal
                os.killpg(p.pid, signal.SIGTERM) if os.name == "posix" else p.terminate()
            except Exception:
                p.terminate()
            put("\n[stopped by user - partial results are kept in the raw CSV]\n")

    def open_out():
        d = os.path.abspath(vars_["out"].get() or "results")
        os.makedirs(d, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(d)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", d])

    def reset():
        for k, (_, d, _) in fields.items():
            vars_[k].set(d)

    def poll():
        try:
            while True:
                line = q.get_nowait()
                if line is None:
                    code = st["proc"].returncode
                    st["proc"] = None
                    run_btn.state(["!disabled"]); graph_btn.state(["!disabled"]); stop_btn.state(["disabled"])
                    status.set("finished" if code == 0 else f"ended (exit code {code})")
                    if st.get("exp") is None:
                        nb.select(log); continue
                    exps = ["grid", "particles", "agents"] if st.get("exp") == "all" else [st.get("exp")]
                    txt = ""
                    for e in exps:
                        fp = os.path.join(st.get("out", "results"), f"{e}_report.txt")
                        if e and os.path.exists(fp):
                            txt += f"===== {e} experiment =====\n" + open(fp).read() + "\n"
                    summ.configure(state="normal"); summ.delete("1.0", "end")
                    summ.insert("end", txt or "No performance summary for this run (see the Log tab).")
                    summ.configure(state="disabled"); nb.select(summ)
                    continue
                parts = line.split("\r")
                for p_ in parts[:-1]:
                    if p_.strip():
                        status.set("running... " + p_.strip())
                if parts[-1].strip():
                    put(parts[-1] if parts[-1].endswith("\n") else parts[-1] + "\n")
        except queue.Empty:
            pass
        root.after(150, poll)

    run_btn = ttk.Button(btns, text="Run", command=start); run_btn.grid(row=0, column=0, padx=3)
    stop_btn = ttk.Button(btns, text="Stop", command=stop); stop_btn.grid(row=0, column=1, padx=3)
    stop_btn.state(["disabled"])
    graph_btn = ttk.Button(btns, text="Make graphs", command=make_graphs); graph_btn.grid(row=0, column=2, padx=3)
    ttk.Button(btns, text="Open results folder", command=open_out).grid(row=0, column=3, padx=3)
    ttk.Button(btns, text="Reset values", command=reset).grid(row=0, column=4, padx=3)
    root.protocol("WM_DELETE_WINDOW", lambda: (stop(), root.destroy()))
    poll()
    root.mainloop()


# --------------------------------------------------------------------------- #
# Self test
# --------------------------------------------------------------------------- #
def selftest():
    rng = np.random.default_rng(0)
    grid = Grid(3, 5, 0.15, rng)
    N, K = grid.N, 2
    starts, goals, _ = gen_case(grid, "random_pairs", K, rng)
    truth, codes, _ = simulate(grid, starts, goals, 0.2, 0.15, rng)
    T = len(codes)
    P = transition_matrix(grid, 0.0, np.float64).toarray()
    lut = emission_lut(0.15)

    def Lk(t):
        E = lut[codes[t]][:, grid.pat]
        return 0.5 * (np.outer(E[0], E[1]) + np.outer(E[1], E[0]))

    # dense brute force filter
    alpha, F = [], None
    for t in range(T):
        B = np.full((N, N), 1.0 / N ** 2) if t == 0 else P.T @ alpha[-1] @ P
        B = B * Lk(t); alpha.append(B / B.sum())
    mf = np.array([a.sum(1) for a in alpha])
    lag = 3
    ms = np.empty((T, N))
    for k in range(T):
        t_end = min(k + lag, T - 1)
        beta = np.ones((N, N))
        for j in range(t_end, k, -1):
            beta = P @ (Lk(j) * beta) @ P.T
        g = alpha[k] * beta
        ms[k] = g.sum(1) / g.sum()
    hmm = JointHMM(grid, K, 0.15, 0.0, np.float64)
    _, _, _, mf2, ms2 = hmm.run(codes, lag, keep=True)
    e1, e2 = np.abs(mf - mf2).max(), np.abs(ms - ms2).max()
    print(f"HMM filter  vs dense brute force: max|diff| = {e1:.2e}")
    print(f"HMM smoother vs dense brute force: max|diff| = {e2:.2e}")
    assert e1 < 1e-10 and e2 < 1e-10
    _, inten = run_pf(grid, codes, 300_000, 0.15, 0.0, np.random.default_rng(1), keep=True)
    tv = 0.5 * np.abs(inten - mf).sum(1).max()
    print(f"PF(300k) vs exact filter: max TV distance over time = {tv:.3f}")
    assert tv < 0.05
    # K=3 sanity against brute force on a tiny map
    g3 = Grid(3, 3, 0.0, rng); s3, gl3, _ = gen_case(g3, "random_pairs", 3, rng)
    tr3, c3, _ = simulate(g3, s3, gl3, 0.1, 0.1, rng)
    h3 = JointHMM(g3, 3, 0.1, 0.0, np.float64)
    m3 = h3.run(c3, 0, keep=True)[3]
    _, inten3 = run_pf(g3, c3, 200_000, 0.1, 0.0, np.random.default_rng(2), keep=True)
    print(f"K=3: PF vs exact TV = {0.5 * np.abs(inten3 - m3).sum(1).max():.3f}")
    assert 0.5 * np.abs(inten3 - m3).sum(1).max() < 0.05
    # Kalman update/predict vs the analytic steady-state covariance (scalar Riccati, per axis)
    rg = np.random.default_rng(5)
    q_, sig2, Tn = 0.5, 4.0, 40000
    x = np.cumsum(rg.normal(0, np.sqrt(q_), (Tn, 2)), axis=0)
    zs = x + rg.normal(0, np.sqrt(sig2), (Tn, 2))
    m_, P_ = np.zeros(2), 1e3 * np.eye(2)
    err = np.empty((Tn, 2))
    for t in range(Tn):
        if t > 0:
            P_ = P_ + q_ * np.eye(2)
        m_, P_ = kf_update(m_, P_, zs[t], sig2 * np.eye(2))
        err[t] = m_ - x[t]
    P_theory = (-q_ + np.sqrt(q_ ** 2 + 4 * q_ * sig2)) / 2
    mse = (err[Tn // 2:] ** 2).mean()
    print(f"Kalman: empirical MSE/axis {mse:.3f} vs Riccati steady state {P_theory:.3f}")
    assert abs(mse - P_theory) / P_theory < 0.05
    # truth: agents hold still once they reach their goal
    g2 = Grid(12, 12, 0.25, rg); s2, gl2, _ = gen_case(g2, 2, 2, rg)
    tr2, _, rc2 = simulate(g2, s2, gl2, 0.2, 0.1, rg)
    for k in range(2):
        f = int(np.argmax(tr2[:, k] == gl2[k]))
        assert rc2 and (tr2[f:, k] == gl2[k]).all()
    print("agents stay at their goal after arriving: ok")
    print("selftest passed")


# --------------------------------------------------------------------------- #
def make_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "limits", "layout", "grid", "particles", "agents", "all", "gui"])
    ap.add_argument("--sizes", default=DEFAULT_SIZES)
    ap.add_argument("--cases", default="1,2,3", help="grid/particles: test cases (1 none, 2 crossover, 3 near start/goal)")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--particles", default=None,
                    help="grid: int (default 3000); agents: comma list (default 10000,100000)")
    ap.add_argument("--counts", default="1000,3000,10000,30000,100000", help="particles experiment")
    ap.add_argument("--agents", default="2,3,4,5,6", help="agents experiment")
    ap.add_argument("--lag", type=int, default=5, help="fixed-lag smoother lag (0 = off)")
    ap.add_argument("--eps-s", type=float, default=0.1, dest="eps_s")
    ap.add_argument("--eps-m", type=float, default=0.1, dest="eps_m")
    ap.add_argument("--p-stay", type=float, default=0.0, dest="p_stay")
    ap.add_argument("--density", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--hmm-cap", type=float, default=25e6, dest="hmm_cap", help="max joint states for exact HMM")
    ap.add_argument("--smooth-cap", type=float, default=3e6, dest="smooth_cap", help="max joint states for smoother")
    ap.add_argument("--heavy-trials", type=int, default=2, dest="heavy_trials",
                    help="exact HMM on >4M states only for the first n trials")
    ap.add_argument("--no-hmm", action="store_true")
    ap.add_argument("--motion", choices=["shortest", "random_walk"], default="shortest",
                    help="truth motion: robots follow shortest paths to goals (lab spec) or random-walk (matches the filters' model)")
    ap.add_argument("--no-kalman", action="store_true", dest="no_kalman")
    ap.add_argument("--kalman-q", type=float, default=0.5, dest="kalman_q", help="Kalman process variance per axis")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--heavy-workers", type=int, default=1, dest="heavy_workers")
    ap.add_argument("--out", default="results")
    return ap


def main():
    ap = make_parser()
    if len(sys.argv) == 1:
        return run_gui()
    args = ap.parse_args()
    if args.cmd == "gui":
        return run_gui()
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "limits":
        return print_limits()
    validate(args)
    if args.cmd == "layout":
        return run_layout(args)
    exps = ["grid", "particles", "agents"] if args.cmd == "all" else [args.cmd]
    user_particles = args.particles
    for exp in exps:
        if exp == "grid":
            args.particles = int(user_particles.split(",")[0]) if user_particles else 3000
        elif exp == "agents":
            args.particles = user_particles or "10000,100000"
        run_experiment(args, exp)


if __name__ == "__main__":
    main()