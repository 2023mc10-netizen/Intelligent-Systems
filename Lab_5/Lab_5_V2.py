#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HMM / Particle-Filter / Kalman Localization Suite
=================================================

A four-tab Tkinter (ttk.Notebook) desktop application with embedded Matplotlib
figures.  Dependencies: numpy, matplotlib, tkinter (stdlib).  SciPy is used for the
assignment problem when available and replaced by a built-in Hungarian solver
otherwise.

World model (shared by every tab)
---------------------------------
* Grid world with obstacles; the robot random-walks to a uniformly chosen free
  4-neighbour at every step (HMM transition model).  MOVEMENT NOISE: with probability
  mu the robot fails to move and stays in its cell, so  T = (1-mu) T_walk + mu I.
  Truth and filters use the same mu (slider on every tab).
* Four noisy IR sensors, ordered E, N, W, S.  A sensor reads 1 when the adjacent
  cell is an obstacle / outside the map, and every bit is flipped independently
  with probability epsilon:   P(z | cell) = (1-eps)^(4-d) * eps^d,  d = Hamming
  distance between the true and the observed 4-bit pattern.
* Manhattan distance is used as the localisation error everywhere.

Tabs
----
Case 1  Variable grid (sliders) with 25 % obstacles, connectivity guaranteed.
        HMM fixed-interval smoothing (forward-backward) vs particle filter,
        scored with element-wise array matching of ground-truth / estimated paths.
Case 2  Particle-filter scaling on a large fixed 30x30 grid: 1,000 ... 100,000
        particles, belief heat-maps, error curves, ESS, accuracy/runtime sweep.
Case 3  Particle filter vs a grid-mapped (discrete) Kalman filter, Manhattan
        error over time, optional Monte-Carlo averaging.
Case 4  Variable grid + N >= 2 agents producing *anonymous* (shuffled) sensor
        readings.  Two scalable particle filters: SMC-PHD (O(N*P)) and a joint
        particle filter whose weights marginalise over all data associations
        (exact permanent via Ryser for N <= 7, sampled associations beyond).
        The ground-truth paths follow a selectable scenario; the default makes the
        agents' paths OVERLAP (crossover: all agents are in the same cell at the same
        time mid-run; "close start/goal": start and goal cells are neighbours and the
        agents meet twice).  Overlap statistics are shown on the map (shared cells in
        yellow), in the error plots (shaded steps) and in the report (error during
        overlap vs elsewhere).

Grid sizes: every tab accepts grids up to 100 x 100 (Case 2 has a grid-size slider as well).
The HMM forward/backward recursions use the sparse 4-neighbour transition structure
(O(n) per step, no dense n x n matrix), so a 100 x 100 map with ~7,500 free cells is cheap.

Case 4 also has a CAPACITY SWEEP: N = 2 ... N_max agents, many Monte-Carlo trials per N,
per-agent accuracy / all-agents-correct / lock-on rate / error / runtime versus N with 95 %
confidence bands and every individual trial plotted (the run-to-run spread is large).

Run:  python hmm_localization_suite.py
"""

import time
import traceback
from collections import deque
from types import SimpleNamespace

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse, Patch

# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #
OBSTACLE_FRACTION = 0.25
SENSOR_ORDER = "ENWS"
# (d_row, d_col) for the sensors E, N, W, S
SENSOR_DELTAS = np.array([(0, 1), (-1, 0), (0, -1), (1, 0)])
OBST_COLOR = "#2f2f2f"
OVERLAP_COLOR = "#ffd54f"
C_GT, C_SMOOTH, C_FILTER, C_PF, C_KF = "#111111", "#1f77b4", "#7f7f7f", "#d62728", "#2ca02c"
AGENT_COLORS = matplotlib.colormaps["tab10"].colors


# --------------------------------------------------------------------------- #
#  Assignment problem (Hungarian algorithm)
# --------------------------------------------------------------------------- #
def _hungarian_py(cost):
    """Pure-python O(n^3) Hungarian algorithm (rectangular OK). Returns (rows, cols)."""
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    transposed = False
    if n > m:
        cost, n, m, transposed = cost.T, m, n, True
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [inf] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    rows, cols = np.array(rows), np.array(cols)
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order], cols[order]


try:  # prefer SciPy when it is installed
    from scipy.optimize import linear_sum_assignment as linear_assignment
except Exception:  # pragma: no cover - fallback path
    linear_assignment = _hungarian_py


# --------------------------------------------------------------------------- #
#  Grid world
# --------------------------------------------------------------------------- #
def _label_components(free):
    """4-connected component labelling of a boolean mask -> (labels, sizes)."""
    rows, cols = free.shape
    labels = np.zeros((rows, cols), dtype=np.int32)
    sizes, cur = [], 0
    for r0, c0 in np.argwhere(free):
        if labels[r0, c0]:
            continue
        cur += 1
        labels[r0, c0] = cur
        queue, count = deque([(r0, c0)]), 0
        while queue:
            r, c = queue.popleft()
            count += 1
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols and free[rr, cc] and not labels[rr, cc]:
                    labels[rr, cc] = cur
                    queue.append((rr, cc))
        sizes.append(count)
    return labels, np.array(sizes)


class GridWorld:
    """Obstacle grid + HMM model (transition, sensor) in free-cell index space."""

    def __init__(self, obstacles):
        obs = np.asarray(obstacles, dtype=bool)
        self.obstacles = obs
        self.free = ~obs
        self.rows, self.cols = obs.shape
        self.cells = np.argwhere(self.free)                   # (n, 2) row, col
        self.n = len(self.cells)
        self.index = np.full(obs.shape, -1, dtype=np.int64)
        self.index[self.free] = np.arange(self.n)
        self.mscale = float(np.clip(25.0 / max(self.rows, self.cols), 0.35, 1.0))  # marker size factor
        self.stay = 0.0                                       # movement noise: P(robot does not move)
        self._build_tables()
        self._T = None
        self._T_stay = None

    # -- construction --------------------------------------------------- #
    @classmethod
    def random(cls, rows, cols, frac=OBSTACLE_FRACTION, rng=None):
        """Random map with exactly round(frac*rows*cols) obstacles whose free cells
        form ONE 4-connected component (so a valid path between any two free cells
        exists).  Method: sample obstacles, turn every free cell outside the largest
        component into an obstacle, then re-open obstacle cells that touch the main
        component until the obstacle budget is met again (re-opening such a cell can
        never disconnect the map)."""
        rng = np.random.default_rng(rng)
        total = rows * cols
        k = min(int(round(frac * total)), total - 2)
        flat = np.zeros(total, dtype=bool)
        flat[rng.choice(total, size=k, replace=False)] = True
        obs = flat.reshape(rows, cols)
        labels, sizes = _label_components(~obs)
        main = int(np.argmax(sizes)) + 1
        obs = obs | (labels != main)
        for _ in range(int(obs.sum()) - k):
            fp = np.pad(~obs, 1)
            adjacent = fp[:-2, 1:-1] | fp[2:, 1:-1] | fp[1:-1, :-2] | fp[1:-1, 2:]
            cand = np.argwhere(obs & adjacent)
            r, c = cand[rng.integers(len(cand))]
            obs[r, c] = False
        world = cls(obs)
        assert _label_components(world.free)[1].size == 1, "map must be connected"
        return world

    def _build_tables(self):
        n, cells = self.n, self.cells
        padded = np.pad(self.obstacles, 1, constant_values=True)
        idx_pad = np.pad(self.index, 1, constant_values=-1)
        bits = np.zeros((n, 4), dtype=np.int8)
        nb = np.empty((n, 4), dtype=np.int64)
        for k, (dr, dc) in enumerate(SENSOR_DELTAS):
            r, c = cells[:, 0] + 1 + dr, cells[:, 1] + 1 + dc
            bits[:, k] = padded[r, c]
            nb[:, k] = idx_pad[r, c]
        order = np.argsort(nb < 0, axis=1, kind="stable")      # valid neighbours first
        nb = np.take_along_axis(nb, order, axis=1)
        count = (nb >= 0).sum(axis=1)
        iso = count == 0                                       # only if n == 1
        nb[iso, 0] = np.arange(n)[iso]
        count[iso] = 1
        self.bits, self.nbr, self.nbr_count = bits, nb, count
        # 5-cell windows (cell + neighbours) used for mode extraction
        valid = np.arange(4)[None, :] < count[:, None]
        self.win = np.concatenate([np.arange(n)[:, None], np.where(valid, nb, 0)], axis=1)
        self.win_valid = np.concatenate([np.ones((n, 1), bool), valid], axis=1)

    @property
    def T(self):
        """Dense HMM transition matrix T[i, j] = P(next=j | current=i) (reference only)."""
        if self._T is None or self._T_stay != self.stay:
            T = np.zeros((self.n, self.n))
            for k in range(4):
                ok = k < self.nbr_count
                T[np.arange(self.n)[ok], self.nbr[ok, k]] = 1.0 / self.nbr_count[ok]
            self._T = (1.0 - self.stay) * T + self.stay * np.eye(self.n)
            self._T_stay = self.stay
        return self._T

    def propagate(self, a):
        """a @ T without forming T: (a T)[j] = (1-mu) sum_i a[i]/deg(i) [j in nbr(i)] + mu a[j].  O(n)."""
        share = a / self.nbr_count
        out = np.zeros(self.n)
        for k in range(4):
            ok = k < self.nbr_count
            out += np.bincount(self.nbr[ok, k], weights=share[ok], minlength=self.n)
        return (1.0 - self.stay) * out + self.stay * a

    def back(self, v):
        """T @ v without forming T: (T v)[i] = (1-mu) mean of v over nbr(i) + mu v[i].  O(n)."""
        out = np.zeros(self.n)
        for k in range(4):
            ok = k < self.nbr_count
            out[ok] += v[self.nbr[ok, k]]
        return (1.0 - self.stay) * out / self.nbr_count + self.stay * v

    # -- dynamics / sensing ---------------------------------------------- #
    def step(self, states, rng):
        """Vectorised noisy random-walk step: stay with probability mu, else a uniform neighbour."""
        states = np.asarray(states)
        k = (rng.random(states.shape) * self.nbr_count[states]).astype(np.int64)
        nxt = self.nbr[states, k]
        if self.stay > 0:
            nxt = np.where(rng.random(states.shape) < self.stay, states, nxt)
        return nxt

    def simulate(self, steps, rng, n_agents=None):
        """Ground-truth trajectory (steps,) or (steps, n_agents) of state indices."""
        shape = () if n_agents is None else (n_agents,)
        s = rng.integers(self.n, size=shape)
        out = [s]
        for _ in range(steps - 1):
            s = self.step(s, rng)
            out.append(s)
        return np.array(out)

    def observe(self, states, eps, rng):
        """Noisy 4-bit readings for state indices (any shape) -> shape + (4,)."""
        bits = self.bits[states]
        flips = (rng.random(bits.shape) < eps).astype(np.int8)
        return bits ^ flips

    def likelihood_many(self, obs, eps):
        """P(reading | cell) for each reading (K,4) -> (K, n)."""
        obs = np.asarray(obs).reshape(-1, 4)
        matches = (self.bits[None, :, :] == obs[:, None, :]).sum(axis=2)
        table = np.array([eps ** (4 - m) * (1 - eps) ** m for m in range(5)])
        return table[matches]

    # -- helpers ----------------------------------------------------------- #
    def manhattan(self, a, b):
        return np.abs(self.cells[a] - self.cells[b]).sum(axis=-1)


# --------------------------------------------------------------------------- #
#  Single-agent estimators
# --------------------------------------------------------------------------- #
def hmm_forward(world, liks):
    """Forward (filtering) recursion; returns alpha (T, n)."""
    alphas = np.empty_like(liks)
    a = liks[0] / liks[0].sum()
    alphas[0] = a
    for t in range(1, len(liks)):
        a = liks[t] * world.propagate(a)
        a /= a.sum()
        alphas[t] = a
    return alphas


def hmm_smooth(world, liks, alphas):
    """Fixed-interval smoothing (forward-backward); returns gamma (T, n)."""
    gammas = np.empty_like(alphas)
    gammas[-1] = alphas[-1]
    beta = np.ones(world.n)
    for t in range(len(liks) - 2, -1, -1):
        beta = world.back(liks[t + 1] * beta)
        beta /= beta.sum()
        g = alphas[t] * beta
        gammas[t] = g / g.sum()
    return gammas


def systematic_resample(w, rng):
    """Systematic resampling; w must be normalised."""
    n = len(w)
    pos = (rng.random() + np.arange(n)) / n
    cs = np.cumsum(w)
    cs[-1] = 1.0
    return np.searchsorted(cs, pos)


def run_particle_filter(world, liks, n_particles, rng, record_hist=True):
    """Bootstrap particle filter (uniform prior, systematic resampling every step).
    Posterior = weighted particle histogram *before* resampling; estimate = its mode."""
    T, n = liks.shape
    parts = rng.integers(n, size=n_particles)
    est = np.empty(T, dtype=np.int64)
    ess = np.empty(T)
    hist = np.empty((T, n)) if record_hist else None
    t0 = time.perf_counter()
    for t in range(T):
        if t > 0:
            parts = world.step(parts, rng)
        w = liks[t][parts]
        w = w / w.sum()
        ess[t] = 1.0 / np.sum(w * w)
        h = np.bincount(parts, weights=w, minlength=n)
        est[t] = int(h.argmax())
        if record_hist:
            hist[t] = h
        parts = parts[systematic_resample(w, rng)]
    return SimpleNamespace(est=est, ess=ess, hist=hist, elapsed=time.perf_counter() - t0,
                           n_particles=n_particles)


class GridKalmanFilter:
    """Grid-mapped (discrete) Kalman filter.

    * State: continuous (row, col) position, random-walk model F = I with process
      covariance Q = average second moment of one grid step.
    * The 4-bit sensor is not Gaussian, so each reading is converted into a
      pseudo-position measurement by moment-matching its likelihood map over the free
      cells:  z = sum_s w_s c_s,  R = cov_w(c) + r_floor*I.
    * Grid mapping: the Gaussian posterior is evaluated on the free cells and
      renormalised -> a discrete belief; the estimate is its mode (the free cell with
      the smallest Mahalanobis distance); a mean that drifts into a wall is snapped back
      onto the map.
    """

    def __init__(self, world, r_floor=0.10):
        self.world = world
        self.cells = world.cells.astype(float)
        self.r_floor = r_floor
        Q = np.zeros((2, 2))
        for k in range(4):
            ok = k < world.nbr_count
            d = self.cells[world.nbr[ok, k]] - self.cells[ok]
            Q += (d[:, :, None] * d[:, None, :] / world.nbr_count[ok][:, None, None]).sum(0)
        self.Q = (1.0 - world.stay) * Q / world.n + 1e-6 * np.eye(2)

    def run(self, liks):
        world, cells = self.world, self.cells
        T, n = liks.shape
        eye = np.eye(2)
        m = cells.mean(axis=0)
        P = np.cov(cells.T) + eye
        means, covs = np.empty((T, 2)), np.empty((T, 2, 2))
        belief, est = np.empty((T, n)), np.empty(T, dtype=np.int64)
        t0 = time.perf_counter()
        for t in range(T):
            if t > 0:
                P = P + self.Q                                   # predict (F = I)
            w = liks[t] / liks[t].sum()
            z = w @ cells
            dz = cells - z
            R = (dz * w[:, None]).T @ dz + self.r_floor * eye    # pseudo-measurement
            K = P @ np.linalg.inv(P + R)
            m = m + K @ (z - m)
            P = (eye - K) @ P
            P = 0.5 * (P + P.T) + 1e-9 * eye
            d = cells - m
            md2 = np.einsum("ni,ij,nj->n", d, np.linalg.inv(P), d)
            b = np.exp(-0.5 * (md2 - md2.min()))
            b /= b.sum()
            est[t] = int(np.argmax(b))
            r, c = int(round(m[0])), int(round(m[1]))
            if not (0 <= r < world.rows and 0 <= c < world.cols) or world.obstacles[r, c]:
                m = cells[est[t]].copy()                         # snap onto the map
            means[t], covs[t], belief[t] = m, P, b
        return SimpleNamespace(est=est, means=means, covs=covs, hist=belief,
                               elapsed=time.perf_counter() - t0)


# --------------------------------------------------------------------------- #
#  Multi-agent estimators with anonymous measurements
# --------------------------------------------------------------------------- #
def extract_modes(world, h, k):
    """Pick k cells from an intensity map h (total mass ~k): repeatedly take the
    5-cell window with the most mass, report its peak cell and consume one unit."""
    h = h.copy()
    out = []
    for _ in range(k):
        mass = (h[world.win] * world.win_valid).sum(axis=1)
        c = int(np.argmax(mass))
        cells_in = world.win[c][world.win_valid[c]]
        out.append(int(cells_in[np.argmax(h[cells_in])]))
        m = h[cells_in].sum()
        h[cells_in] *= max(0.0, 1.0 - 1.0 / m) if m > 0 else 0.0
    return np.array(out)


def _permanent_ryser(A):
    """Exact permanents of a batch of N x N matrices (P, N, N), vectorised Ryser."""
    P, N, _ = A.shape
    masks = ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1).astype(float)
    sign = (-1.0) ** (N - masks.sum(axis=1))
    out = np.empty(P)
    chunk = max(1, int(4e6 // ((1 << N) * N)))
    for a in range(0, P, chunk):
        rs = np.einsum("pij,sj->psi", A[a:a + chunk], masks, optimize=True)
        out[a:a + chunk] = (rs.prod(axis=2) * sign).sum(axis=1)
    return np.maximum(out, 1e-300)


def _permanent_sis(A, rng, samples=4):
    """Unbiased sequential-importance-sampling estimate of the permanents of (P, N, N):
    rows are assigned to columns one at a time with probability proportional to the
    entries; the estimate of one sample is the product of the remaining row sums."""
    P, N, _ = A.shape
    est = np.zeros(P)
    ar = np.arange(P)
    for _ in range(samples):
        used = np.zeros((P, N), dtype=bool)
        val = np.ones(P)
        for i in rng.permutation(N):
            row = np.where(used, 0.0, A[:, i, :])
            rs = row.sum(axis=1)
            val *= rs
            u = rng.random(P) * rs
            j = np.minimum((np.cumsum(row, axis=1) < u[:, None]).sum(axis=1), N - 1)
            used[ar, j] = True
        est += val
    return np.maximum(est / samples, 1e-300)


def association_weights(A, rng, exact_max=7):
    """w_p = sum over all assignments of readings to agents of prod_i A[p, i, pi(i)]."""
    if A.shape[1] <= exact_max:
        return _permanent_ryser(A)
    return _permanent_sis(A, rng)


def phd_filter(world, obs_sets, n_agents, per_agent, eps, rng):
    """SMC-PHD filter for a known number of agents and anonymous readings.

    Particles carry intensity mass (total = N).  Update with pD = 1, no clutter:
        w_p <- w_p * sum_j L_j(s_p) / sum_q w_q L_j(s_q)
    so each reading distributes exactly one unit of mass over the cells it can explain.
    No association is ever enumerated: cost O(N * P) per step."""
    T = len(obs_sets)
    n, N = world.n, n_agents
    M = N * per_agent
    s = rng.integers(n, size=M)
    est = np.empty((T, N), dtype=np.int64)
    ess = np.empty(T)
    hist = np.empty((T, n))
    t0 = time.perf_counter()
    w = np.full(M, N / M)
    for t in range(T):
        if t > 0:
            s = world.step(s, rng)
        Ls = world.likelihood_many(obs_sets[t], eps)[:, s]         # (N, M)
        C = Ls @ w
        w = w * (Ls / C[:, None]).sum(axis=0)
        ess[t] = w.sum() ** 2 / np.sum(w * w)
        h = np.bincount(s, weights=w, minlength=n)
        hist[t] = h
        est[t] = extract_modes(world, h, N)
        s = s[systematic_resample(w / w.sum(), rng)]
        w = np.full(M, N / M)
    return SimpleNamespace(est=est, ess=ess, hist=hist, elapsed=time.perf_counter() - t0,
                           n_particles=M, name="SMC-PHD")


def joint_pf(world, obs_sets, n_agents, n_particles, eps, rng, recover=0.02):
    """Joint-state particle filter: a particle is the tuple of all N agent positions and
    its weight marginalises over every way the anonymous readings could have been produced
    (matrix permanent: exact for N <= 7, sampled associations beyond)."""
    T = len(obs_sets)
    n, N, P = world.n, n_agents, n_particles
    S = rng.integers(n, size=(P, N))
    est = np.empty((T, N), dtype=np.int64)
    ess = np.empty(T)
    hist = np.empty((T, n))
    t0 = time.perf_counter()
    for t in range(T):
        if t > 0:
            S = world.step(S, rng)
            m = int(recover * P)                                   # recovery particles
            if m:
                idx = rng.choice(P, size=m, replace=False)
                S[idx] = rng.integers(n, size=(m, N))
        L = world.likelihood_many(obs_sets[t], eps)                # (N readings, n)
        A = np.transpose(L[:, S], (1, 2, 0))                       # (P, agent, reading)
        w = association_weights(A, rng)
        w = w / w.sum()
        ess[t] = 1.0 / np.sum(w * w)
        h = np.bincount(S.ravel(), weights=np.repeat(w, N), minlength=n) * N
        hist[t] = h
        est[t] = extract_modes(world, h, N)
        S = S[systematic_resample(w, rng)]
    return SimpleNamespace(est=est, ess=ess, hist=hist, elapsed=time.perf_counter() - t0,
                           n_particles=P, name="Joint PF")


def evaluate_sets(world, est, truth):
    """Optimal (Hungarian) matching of estimated cells to true agents at every step.
    Returns per-step per-agent Manhattan error (T, N) and matched estimate index (T, N)."""
    T, N = truth.shape
    err = np.zeros((T, N))
    match = np.zeros((T, N), dtype=int)
    for t in range(T):
        C = np.abs(world.cells[est[t]][:, None, :] - world.cells[truth[t]][None, :, :]).sum(axis=2)
        r, c = linear_assignment(C)
        err[t, c] = C[r, c]
        match[t, c] = r
    return err, match


# --------------------------------------------------------------------------- #
#  Multi-agent ground-truth scenarios with controlled path overlap
# --------------------------------------------------------------------------- #
SCENARIOS = ["Crossover (paths overlap)",
             "Close start/goal (multiple overlaps)",
             "No overlap (disjoint regions)",
             "Independent random walks"]


def bfs_tree(world, src):
    """BFS over the free-cell graph from cell `src`: (distances, parents).  Following the
    parents from any cell leads along a shortest path back to `src`."""
    dist = np.full(world.n, -1, dtype=np.int64)
    par = np.full(world.n, -1, dtype=np.int64)
    dist[src] = 0
    queue = deque([src])
    while queue:
        u = queue.popleft()
        for k in range(world.nbr_count[u]):
            v = int(world.nbr[u, k])
            if dist[v] < 0:
                dist[v], par[v] = dist[u] + 1, u
                queue.append(v)
    return dist, par


def _parity(world):
    """Checkerboard colour of every free cell.  The grid graph is bipartite, so the
    shortest-path distance between two cells has the parity of their colour difference."""
    return world.cells.sum(axis=1) & 1


def _feasible(dt, d, stay):
    """Can a walker get from distance d to the goal in EXACTLY dt steps?  Needs d <= dt and,
    without movement noise, dt - d even (a walker must move every step); with noise the
    walker may also stay put, so the parity condition disappears."""
    return (d <= dt) & (((dt - d) % 2 == 0) | (stay > 0))


def _segment(world, a, b, dt, rng):
    """Valid noisy-walk path from cell a to cell b of EXACTLY dt steps (dt+1 cells): a shortest
    path padded with back-and-forth detours (u -> v -> u) and, if movement noise is on,
    'stay' steps (about Binomial(dt, mu) of them, as far as the slack allows)."""
    dist, par = bfs_tree(world, b)
    d = int(dist[a])
    slack = dt - d
    if not _feasible(dt, d, world.stay):
        raise ValueError("infeasible segment")
    path = [int(a)]
    while path[-1] != b:
        path.append(int(par[path[-1]]))
    k = 0
    if world.stay > 0:
        k = min(int(rng.binomial(dt, world.stay)), slack)
        if (slack - k) % 2:
            k += 1
    for _ in range((slack - k) // 2):
        i = int(rng.integers(len(path)))
        u = path[i]
        v = int(world.nbr[u, rng.integers(world.nbr_count[u])])
        path[i + 1:i + 1] = [v, u]
    for _ in range(k):
        i = int(rng.integers(len(path)))
        path.insert(i, path[i])
    return path


def _walk_through(world, waypoints, steps, rng):
    """Path of `steps` cells passing through the (time, cell) waypoints (sorted by time,
    first time = 0); an ordinary noisy random walk continues after the last waypoint."""
    path = [int(waypoints[0][1])]
    for (t0, a), (t1, b) in zip(waypoints[:-1], waypoints[1:]):
        path += _segment(world, a, b, t1 - t0, rng)[1:]
    s = path[-1]
    while len(path) < steps:
        s = int(world.step(np.array([s]), rng)[0])
        path.append(s)
    return path[:steps]


def scenario_crossover(world, N, steps, rng):
    """All N agents start in different cells and reach the SAME cell m at the SAME time
    t_m = (steps-1)//2 (their paths cross); afterwards each continues as a noisy random walk."""
    stay = world.stay
    tm = max(2, (steps - 1) // 2)
    reach = tm if stay == 0 else max(2, int(round(tm * (1 - stay))))     # leave slack for 'stay' steps
    best = None
    for m in rng.permutation(world.n)[:40]:
        dist, _ = bfs_tree(world, int(m))
        cand = []
        for lim in (reach, tm):
            for dmin in (2, 1):
                cand = np.flatnonzero((dist >= dmin) & (dist <= lim) & _feasible(tm, dist, stay))
                if len(cand):
                    break
            if len(cand):
                break
        score = min(len(cand), N)
        if best is None or score > best[0]:
            best = (score, int(m), cand, dist)
        if score >= N:
            break
    if best is None or best[0] == 0:
        return None
    _, m, cand, dist = best
    if len(cand) >= N:                                   # distinct starts, far ones preferred
        p = dist[cand].astype(float)
        starts = rng.choice(cand, size=N, replace=False, p=p / p.sum())
    else:
        starts = rng.choice(cand, size=N, replace=True)
    paths = [_walk_through(world, [(0, int(s)), (tm, m)], steps, rng) for s in starts]
    return np.array(paths).T


def scenario_close(world, N, steps, rng):
    """Start cells and goal cells are close together and the agents meet twice on the way
    (t = steps/3 and 2*steps/3), so their paths overlap many times."""
    stay = world.stay
    par = _parity(world)
    T1, T2, TE = steps // 3, (2 * steps) // 3, steps - 1
    c = int(rng.integers(world.n))
    dist_c, _ = bfs_tree(world, c)
    pool = np.flatnonzero(np.isin(dist_c, (0, 2)) if stay == 0 else dist_c <= 2)
    starts = rng.choice(pool, size=N, replace=len(pool) < N)
    # first meeting cell: reachable from every start in exactly T1 steps (colour matters only if mu = 0)
    ok_par = (par == (T1 + par[c]) % 2) | (stay > 0)
    cand = np.flatnonzero(ok_par & (dist_c <= min(T1 - 2, 4)))
    if len(cand) == 0:
        cand = np.flatnonzero(ok_par & (dist_c <= max(T1 - 2, 0)))
    if len(cand) == 0:
        return None
    m1 = int(rng.choice(cand))
    # second meeting cell near the first
    dist1, _ = bfs_tree(world, m1)
    dt = T2 - T1
    cand = np.flatnonzero((dist1 >= 1) & (dist1 <= min(dt, 4)) & _feasible(dt, dist1, stay))
    if len(cand) == 0:
        cand = np.flatnonzero(_feasible(dt, dist1, stay))
    m2 = int(rng.choice(cand))
    # goals: the cells nearest to a random cell, reachable from m2 in exactly TE-T2 steps
    dist2, _ = bfs_tree(world, m2)
    dg = TE - T2
    pool = np.flatnonzero(_feasible(dg, dist2, stay))
    gc = int(rng.choice(pool))
    dist_g, _ = bfs_tree(world, gc)
    order = pool[np.argsort(dist_g[pool], kind="stable")]
    goals = order[:N] if len(order) >= N else np.resize(order, N)
    goals = rng.permutation(goals)
    paths = [_walk_through(world, [(0, int(s)), (T1, m1), (T2, m2), (TE, int(g))], steps, rng)
             for s, g in zip(starts, goals)]
    return np.array(paths).T


def scenario_disjoint(world, N, steps, rng):
    """Control case: paths can never share a cell.  The map is split into N connected
    regions (BFS Voronoi cells around farthest-point seeds); agent i noisy-random-walks
    inside region i only."""
    if N > world.n:
        return None
    seeds = [int(rng.integers(world.n))]
    dmin = bfs_tree(world, seeds[0])[0].astype(float)
    while len(seeds) < N:
        s = int(np.argmax(dmin))
        seeds.append(s)
        dmin = np.minimum(dmin, bfs_tree(world, s)[0])
    region = np.full(world.n, -1, dtype=np.int64)
    queue = deque()
    for i, s in enumerate(seeds):
        region[s] = i
        queue.append(s)
    while queue:
        u = queue.popleft()
        for k in range(world.nbr_count[u]):
            v = int(world.nbr[u, k])
            if region[v] < 0:
                region[v] = region[u]
                queue.append(v)
    truth = np.empty((steps, N), dtype=np.int64)
    for i in range(N):
        s = int(rng.choice(np.flatnonzero(region == i)))
        for t in range(steps):
            truth[t, i] = s
            nb = [int(v) for v in world.nbr[s, :world.nbr_count[s]] if region[v] == i]
            if nb and rng.random() >= world.stay:          # a 1-cell region can only stay
                s = int(rng.choice(nb))
    return truth


def make_truth(world, scenario, N, steps, rng):
    """Ground-truth (steps, N) state indices for the chosen scenario (+ a note if the
    scenario was infeasible on this map and independent walks were used instead)."""
    gen = {SCENARIOS[0]: scenario_crossover, SCENARIOS[1]: scenario_close,
           SCENARIOS[2]: scenario_disjoint}.get(scenario)
    truth = gen(world, N, steps, rng) if gen else None
    note = ""
    if truth is None:
        truth = world.simulate(steps, rng, n_agents=N)
        if gen:
            note = "(scenario infeasible on this map: independent walks used)"
    return truth, note


def overlap_stats(world, truth):
    """How much do the true agent paths overlap?
    colocated[t]: two agents are in the same cell;  close[t]: two agents within 1 cell;
    shared[c]: cell c lies on the paths of at least two different agents."""
    T, N = truth.shape
    colocated = np.array([len(set(row.tolist())) < N for row in truth])
    xy = world.cells[truth]                                        # (T, N, 2)
    d = np.abs(xy[:, :, None, :] - xy[:, None, :, :]).sum(-1)      # (T, N, N)
    d = d + np.where(np.eye(N, dtype=bool), 10 ** 6, 0)
    close = d.min(axis=(1, 2)) <= 1
    visits = np.zeros((N, world.n), dtype=bool)
    for i in range(N):
        visits[i, truth[:, i]] = True
    shared = visits.sum(axis=0) >= 2
    return SimpleNamespace(colocated=colocated, close=close, shared=shared)


MULTI_ALGOS = ["SMC-PHD (scalable, O(N*P))", "Joint PF (marginalised associations)"]
ACC_TOL = 1                          # accuracy criterion: agent counts as correct if Manhattan error <= ACC_TOL cells
SWEEP_VARS = ["Number of agents N", "Sensor noise epsilon", "Movement noise"]
LOCK_ERR, LOCK_WIN = 2.0, 5          # "locked on": mean matched error <= 2 cells for 5 consecutive steps


def simulate_multi(world, scenario, N, steps, eps, seed):
    """Ground truth + anonymous (shuffled) readings for N agents; world.stay = movement noise."""
    rng = np.random.default_rng(seed + 1)
    truth, note = make_truth(world, scenario, N, steps, rng)             # (T, N), scenario-controlled overlap
    bits = world.observe(truth, eps, rng)                                # (T, N, 4)
    perms = np.array([rng.permutation(N) for _ in range(steps)])         # shuffle = anonymity
    obs_sets = np.take_along_axis(bits, perms[:, :, None], axis=1)       # reading k came from agent perms[t,k]
    return SimpleNamespace(truth=truth, obs_sets=obs_sets, perms=perms, N=N, steps=steps, eps=eps,
                           name=scenario, note=note, stats=overlap_stats(world, truth), stay=world.stay)


def association_eval(world, est, match, obs_sets, perms, eps):
    """DATA ASSOCIATION made visible.  At every step the N anonymous readings are assigned to
    the N estimated cells by the optimal (Hungarian) assignment on -log P(reading | cell).
    Reading k truly came from agent perms[t, k]; the filter's association is correct when the
    estimate it picked for reading k is the estimate matched to that true agent.
    Returns assign (T, N): estimate index chosen for reading k, and ok (T, N) booleans."""
    T, N = perms.shape
    assign = np.zeros((T, N), dtype=int)
    ok = np.zeros((T, N), dtype=bool)
    for t in range(T):
        L = world.likelihood_many(obs_sets[t], eps)[:, est[t]]          # (reading, estimate)
        r, c = linear_assignment(-np.log(np.maximum(L, 1e-300)))
        assign[t, r] = c
        ok[t] = assign[t] == match[t, perms[t]]
    return assign, ok


def run_multi_filter(world, algo_index, scn, per_agent, seed):
    """Run SMC-PHD (0) or the joint PF (1) on a scenario and score it (Hungarian matching)."""
    rng = np.random.default_rng(seed + 7)
    if algo_index == 0:
        res = phd_filter(world, scn.obs_sets, scn.N, per_agent, scn.eps, rng)
    else:
        res = joint_pf(world, scn.obs_sets, scn.N, min(per_agent * scn.N, 20000), scn.eps, rng)
    res.err, res.match = evaluate_sets(world, res.est, scn.truth)
    res.assign, res.assoc_ok = association_eval(world, res.est, res.match, scn.obs_sets, scn.perms, scn.eps)
    return res


def trial_metrics(err, elapsed, assoc_ok=None):
    """Scalar scores of one run from the matched error array err (T, N).
    acc    : share of agent-steps within ACC_TOL cells in the 2nd half of the run (steady state)
    allok  : share of 2nd-half steps in which EVERY agent is within ACC_TOL cells
    lock   : first step after which the mean error stays <= LOCK_ERR for LOCK_WIN steps (T if never)"""
    T = err.shape[0]
    half = T // 2
    ok = (err.mean(axis=1) <= LOCK_ERR).astype(int)
    run = np.convolve(ok, np.ones(LOCK_WIN, int), mode="valid")
    hit = np.flatnonzero(run == LOCK_WIN)
    return SimpleNamespace(acc=(err[half:] <= ACC_TOL).mean(), allok=(err[half:].max(axis=1) <= ACC_TOL).mean(),
                           mean_err=err.mean(), lock=int(hit[0]) if hit.size else T,
                           locked=bool(hit.size), time=elapsed,
                           assoc=float(assoc_ok[half:].mean()) if assoc_ok is not None else float("nan"))


def chance_baseline(world, N, rng, T=300):
    """Scores of a guesser that reports N uniformly random cells (same Hungarian matching and
    the same metrics).  The denser the agents (N / free cells) the better this 'accuracy'
    gets, so any real accuracy has to be read against it."""
    est = rng.integers(world.n, size=(T, N))
    truth = rng.integers(world.n, size=(T, N))
    err, _ = evaluate_sets(world, est, truth)
    return SimpleNamespace(acc=(err <= ACC_TOL).mean(), allok=(err.max(axis=1) <= ACC_TOL).mean(), mean_err=err.mean())


def single_agent_reference(world, steps, eps, trials, seed):
    """Ceiling: ONE agent with identified readings, exact HMM filter (same eps and movement noise)."""
    accs, errs = [], []
    for k in range(trials):
        rng = np.random.default_rng(seed * 10007 + k + 1)
        gt = world.simulate(steps, rng)
        liks = world.likelihood_many(world.observe(gt, eps, rng), eps)
        err = world.manhattan(gt, hmm_forward(world, liks).argmax(1))
        accs.append((err[steps // 2:] <= ACC_TOL).mean())
        errs.append(err.mean())
    return SimpleNamespace(acc=float(np.mean(accs)), mean_err=float(np.mean(errs)))


def excess_over_chance(acc, chance):
    """Chance-corrected accuracy in [.., 1]: (acc - chance) / (1 - chance).  With N estimated cells matched to
    N true cells, even random guessing scores higher as agents get denser, so raw accuracy can RISE with N."""
    return (acc - chance) / max(1.0 - chance, 1e-9)


def mean_ci(vals):
    """Mean and 95 % half-width (normal approximation) of a list of trial scores."""
    v = np.asarray(vals, float)
    return v.mean(), (1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


# --------------------------------------------------------------------------- #
#  Metrics
# --------------------------------------------------------------------------- #
def path_metrics(world, gt, est):
    """Element-wise comparison of ground-truth and estimated (row, col) path arrays."""
    g, e = world.cells[gt], world.cells[est]
    elem = (g == e)                                    # (T, 2) element-wise equality
    exact = elem.all(axis=1)                           # both coordinates match
    err = np.abs(g - e).sum(axis=1)
    return SimpleNamespace(exact=exact, accuracy=exact.mean(), row_acc=elem[:, 0].mean(),
                           col_acc=elem[:, 1].mean(), err=err, mean_err=err.mean(),
                           final_err=err[-1], within1=(err <= 1).mean())


# --------------------------------------------------------------------------- #
#  Plot helpers
# --------------------------------------------------------------------------- #
def style_grid(ax, world):
    R, C = world.rows, world.cols
    ax.set_xlim(-0.5, C - 0.5)
    ax.set_ylim(R - 0.5, -0.5)
    step = max(1, max(R, C) // 10)
    ax.set_xticks(range(0, C, step))
    ax.set_yticks(range(0, R, step))
    ax.set_xticks(np.arange(-0.5, C, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, R, 1), minor=True)
    if max(R, C) <= 50:                                   # hide the cell grid on very large maps
        ax.grid(which="minor", color="#d0d0d0", linewidth=0.35)
    else:
        ax.grid(which="minor", visible=False)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal")


def draw_map(ax, world):
    cmap = ListedColormap([OBST_COLOR, "#f7f7f7"])
    ax.imshow(world.free.astype(int), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    style_grid(ax, world)


def draw_path(ax, world, idx, color, label, offset=0.0, lw=1.6, ls="-"):
    rc = world.cells[idx].astype(float) + offset
    ax.plot(rc[:, 1], rc[:, 0], ls, color=color, lw=lw, label=label, alpha=0.9)
    ms = 5 * world.mscale
    ax.plot(rc[0, 1], rc[0, 0], "o", color=color, ms=ms, mec="white", mew=0.6)
    ax.plot(rc[-1, 1], rc[-1, 0], "s", color=color, ms=ms, mec="white", mew=0.6)


def draw_belief(ax, world, belief, title, gt=None, est=None, cmap="viridis"):
    arr = np.full((world.rows, world.cols), np.nan)
    arr[world.free] = belief
    cm = matplotlib.colormaps[cmap].copy()
    cm.set_bad(OBST_COLOR)
    im = ax.imshow(np.ma.masked_invalid(arr), cmap=cm, vmin=0, interpolation="nearest")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    style_grid(ax, world)
    if gt is not None:
        g = np.atleast_1d(gt)
        ax.plot(world.cells[g, 1], world.cells[g, 0], "*", color="red", ms=11 * world.mscale, mec="white", mew=0.7,
                label="truth", ls="none")
    if est is not None:
        e = np.atleast_1d(est)
        ax.plot(world.cells[e, 1], world.cells[e, 0], "o", mfc="none", mec="cyan", ms=10 * world.mscale, mew=1.8,
                label="estimate", ls="none")
    ax.set_title(title, fontsize=9)


def shade_runs(ax, mask, label=None, color=OVERLAP_COLOR, alpha=0.4):
    """Shade every run of consecutive True steps of `mask` on a time axis."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    brk = np.diff(idx) > 1
    starts, ends = idx[np.r_[True, brk]], idx[np.r_[brk, True]]
    for k, (a, b) in enumerate(zip(starts, ends)):
        ax.axvspan(a - 0.5, b + 0.5, color=color, alpha=alpha, lw=0, label=label if k == 0 else None)


def small_title(ax, text):
    ax.set_title(text, fontsize=9)


# --------------------------------------------------------------------------- #
#  GUI: common tab machinery
# --------------------------------------------------------------------------- #
class BaseTab(ttk.Frame):
    TITLE = "Case"

    def __init__(self, master):
        super().__init__(master)
        self._started = False
        self._replot_job = None
        self._debounce_job = None
        self.has_result = False
        self.world = None

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        outer = ttk.Frame(self)                              # scrollable control column
        outer.grid(row=0, column=0, sticky="ns")
        cv = tk.Canvas(outer, width=262, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        self.ctrl = ttk.Frame(cv, padding=8)
        self.ctrl.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=self.ctrl, anchor="nw")
        cv.configure(yscrollcommand=vsb.set)
        cv.pack(side="left", fill="y", expand=True)
        vsb.pack(side="right", fill="y")

        def _wheel(e):
            d = -1 if (e.num == 4 or getattr(e, "delta", 0) > 0) else 1
            cv.yview_scroll(d, "units")

        def _bind(_e):
            for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                cv.bind_all(ev, _wheel)

        def _unbind(_e):
            for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                cv.unbind_all(ev)

        cv.bind("<Enter>", _bind)
        cv.bind("<Leave>", _unbind)
        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        self.fig = Figure(figsize=(11, 6.6), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        tb = ttk.Frame(right)
        tb.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self.canvas, tb)
        self.report = tk.Text(right, height=11, wrap="word", font=("Courier", 9), state="disabled",
                              background="#fafafa")
        self.report.grid(row=2, column=0, sticky="ew")
        self.status = tk.StringVar(value="Ready")
        ttk.Label(right, textvariable=self.status, anchor="w", foreground="#555").grid(
            row=3, column=0, sticky="ew")
        self.build_controls()

    # -- widgets ---------------------------------------------------------- #
    def add_header(self, text):
        ttk.Label(self.ctrl, text=text, font=("TkDefaultFont", 10, "bold"), justify="left").pack(
            anchor="w", pady=(0, 4))

    def add_slider(self, label, lo, hi, init, res=1, on_release=None, on_change=None):
        as_int = isinstance(lo, int) and isinstance(res, int)
        var = tk.IntVar(value=init) if as_int else tk.DoubleVar(value=init)
        ttk.Label(self.ctrl, text=label).pack(anchor="w", pady=(6, 0))
        sc = tk.Scale(self.ctrl, from_=lo, to=hi, orient="horizontal", resolution=res,
                      variable=var, length=220)
        sc.pack(fill="x")
        if on_release:
            sc.bind("<ButtonRelease-1>", lambda e: self.safe(on_release))
        if on_change:
            sc.configure(command=lambda v: on_change())
        return var, sc

    def add_seed(self, init=7):
        ttk.Label(self.ctrl, text="Random seed").pack(anchor="w", pady=(6, 0))
        var = tk.IntVar(value=init)
        tk.Spinbox(self.ctrl, from_=0, to=99999, textvariable=var, width=8).pack(anchor="w")
        return var

    def add_button(self, text, fn):
        ttk.Button(self.ctrl, text=text, command=lambda: self.safe(fn)).pack(fill="x", pady=(8, 0))

    def get_seed(self):
        try:
            return int(self.seed_var.get())
        except (tk.TclError, ValueError):
            return 0

    # -- plumbing ----------------------------------------------------------- #
    def build_controls(self):
        raise NotImplementedError

    def on_show(self):
        if not self._started:
            self._started = True
            self.safe(self.first_run)

    def first_run(self):
        raise NotImplementedError

    def safe(self, fn):
        try:
            fn()
        except Exception as exc:                               # surface errors in the GUI
            traceback.print_exc()
            self.idle("Error")
            messagebox.showerror("Error", f"{type(exc).__name__}: {exc}")

    def busy(self, msg):
        self.status.set(msg)
        self.configure(cursor="watch")
        self.update_idletasks()

    def idle(self, msg="Ready"):
        self.status.set(msg)
        self.configure(cursor="")

    def set_report(self, text):
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", text)
        self.report.configure(state="disabled")

    def request_replot(self):
        if self._replot_job is None and self.has_result:
            self._replot_job = self.after_idle(self._do_replot)

    def _do_replot(self):
        self._replot_job = None
        if self.has_result:
            self.safe(self.replot)

    def replot(self):
        raise NotImplementedError

    def clear_fig(self):
        """Clear the figure; reset log scales first so shared/twin axes clear silently."""
        for ax in list(self.fig.axes):
            if ax.get_xscale() != "linear":
                ax.set_xscale("linear")
            if ax.get_yscale() != "linear":
                ax.set_yscale("linear")
        self.fig.clear()

    def finish_draw(self):
        self.canvas.draw_idle()

    def configure_view_slider(self, scale, var, steps):
        scale.configure(to=max(0, steps - 1))
        var.set(min(var.get(), steps - 1))

    def show_map_preview(self, text="New map (no simulation yet)"):
        self.clear_fig()
        ax = self.fig.add_subplot(111)
        draw_map(ax, self.world)
        small_title(ax, text)
        self.finish_draw()


# --------------------------------------------------------------------------- #
#  Case 1: variable grid, smoothing vs particle filter
# --------------------------------------------------------------------------- #
class Case1Tab(BaseTab):
    TITLE = "Case 1: Smoothing vs PF"

    def build_controls(self):
        self.add_header("Variable grid, 25% obstacles\nHMM smoothing vs particle filter")
        self.rows_var, _ = self.add_slider("Grid rows", 4, 100, 8, on_release=self.new_map)
        self.cols_var, _ = self.add_slider("Grid columns", 4, 100, 12, on_release=self.new_map)
        self.steps_var, _ = self.add_slider("Time steps", 10, 200, 40)
        self.eps_var, _ = self.add_slider("Sensor noise epsilon", 0.05, 0.30, 0.20, res=0.01)
        self.move_var, _ = self.add_slider("Movement noise (P of not moving)", 0.0, 0.5, 0.10, res=0.01)
        self.np_var, _ = self.add_slider("PF particles", 50, 5000, 400, res=50)
        self.seed_var = self.add_seed()
        self.add_button("New random map", self.new_map)
        self.add_button("Run simulation", self.run)
        self.view_var, self.view_sc = self.add_slider("View belief at step t", 0, 39, 0,
                                                      on_change=self.request_replot)

    def first_run(self):
        self.new_map()

    def new_map(self):
        rows, cols = self.rows_var.get(), self.cols_var.get()
        rng = np.random.default_rng(self.get_seed() * 31 + rows * 101 + cols)
        self.busy("Generating connected map ...")
        self.world = GridWorld.random(rows, cols, rng=rng)
        self.has_result = False
        self.run()

    def run(self):
        if self.world is None:
            return self.new_map()
        world, seed = self.world, self.get_seed()
        steps, eps, n_part = self.steps_var.get(), self.eps_var.get(), self.np_var.get()
        self.busy("Running HMM smoother and particle filter ...")
        world.stay = stay = self.move_var.get()
        rng = np.random.default_rng(seed + 1)
        gt = world.simulate(steps, rng)
        obs = world.observe(gt, eps, rng)
        liks = world.likelihood_many(obs, eps)
        t0 = time.perf_counter()
        alphas = hmm_forward(world, liks)
        gammas = hmm_smooth(world, liks, alphas)
        t_hmm = time.perf_counter() - t0
        pf = run_particle_filter(world, liks, n_part, np.random.default_rng(seed + 2))
        self.res = SimpleNamespace(
            gt=gt, alphas=alphas, gammas=gammas, pf=pf, t_hmm=t_hmm, steps=steps, eps=eps, stay=stay,
            est={"HMM smoothing": gammas.argmax(1), "HMM filtering": alphas.argmax(1),
                 "Particle filter": pf.est})
        self.metrics = {k: path_metrics(world, gt, v) for k, v in self.res.est.items()}
        self.has_result = True
        self.configure_view_slider(self.view_sc, self.view_var, steps)
        self.replot()
        self.write_report()
        self.idle(f"Done: {world.rows}x{world.cols} grid, {world.n} free cells, "
                  f"{int(world.obstacles.sum())} obstacles "
                  f"({100 * world.obstacles.mean():.1f}%)")

    def write_report(self):
        w, r = self.world, self.res
        lines = [f"Grid {w.rows}x{w.cols}: {w.n} free cells, {int(w.obstacles.sum())} obstacles "
                 f"({100 * w.obstacles.mean():.1f}%), map connected: yes.  steps={r.steps}  eps={r.eps:.2f}  move noise={r.stay:.2f}  "
                 f"PF particles={r.pf.n_particles}",
                 "Element-wise match = (gt_rc == est_rc).all(axis=1) over the (T,2) row/col path arrays", "",
                 f"{'method':<16}{'exact match':>12}{'row match':>11}{'col match':>11}{'<=1 cell':>10}"
                 f"{'mean |err|':>12}{'final |err|':>13}"]
        for name, m in self.metrics.items():
            lines.append(f"{name:<16}{100 * m.accuracy:>11.1f}%{100 * m.row_acc:>10.1f}%"
                         f"{100 * m.col_acc:>10.1f}%{100 * m.within1:>9.1f}%{m.mean_err:>12.2f}{m.final_err:>13.0f}")
        lines += ["", f"Runtime: forward+backward HMM {1000 * r.t_hmm:.1f} ms | "
                      f"PF {1000 * r.pf.elapsed:.1f} ms"]
        self.set_report("\n".join(lines))

    def replot(self):
        world, r = self.world, self.res
        t = min(self.view_var.get(), r.steps - 1)
        self.clear_fig()
        gs = self.fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
        ax_map = self.fig.add_subplot(gs[:, 0])
        ax_err = self.fig.add_subplot(gs[0, 1])
        ax_match = self.fig.add_subplot(gs[0, 2])
        ax_s = self.fig.add_subplot(gs[1, 1])
        ax_p = self.fig.add_subplot(gs[1, 2])

        draw_map(ax_map, world)
        draw_path(ax_map, world, r.gt, C_GT, "ground truth", 0.0, lw=2.2)
        draw_path(ax_map, world, r.est["HMM smoothing"], C_SMOOTH, "HMM smoothing", 0.12, ls="--")
        draw_path(ax_map, world, r.est["Particle filter"], C_PF, "particle filter", -0.12, ls=":")
        ax_map.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3)
        small_title(ax_map, f"{world.rows}x{world.cols} map, {100 * world.obstacles.mean():.0f}% obstacles")

        steps_axis = np.arange(r.steps)
        for name, color in (("HMM smoothing", C_SMOOTH), ("HMM filtering", C_FILTER),
                            ("Particle filter", C_PF)):
            ax_err.plot(steps_axis, self.metrics[name].err, color=color, lw=1.4, label=name)
        ax_err.axvline(t, color="k", lw=0.8, ls=":")
        ax_err.set_xlabel("time step", fontsize=8)
        ax_err.set_ylabel("Manhattan error", fontsize=8)
        ax_err.tick_params(labelsize=7)
        ax_err.legend(fontsize=7)
        small_title(ax_err, "Tracking error vs time")

        names = ["HMM smoothing", "HMM filtering", "Particle filter"]
        mat = np.array([self.metrics[n].exact for n in names]).astype(int)
        ax_match.imshow(mat, aspect="auto", cmap=ListedColormap(["#d62728", "#2ca02c"]), vmin=0, vmax=1,
                        interpolation="nearest", extent=(-0.5, r.steps - 0.5, 2.5, -0.5))
        ax_match.set_yticks(range(3))
        ax_match.set_yticklabels([f"{n}\n{100 * self.metrics[n].accuracy:.0f}%" for n in names], fontsize=7)
        ax_match.set_xlabel("time step", fontsize=8)
        ax_match.tick_params(labelsize=7)
        ax_match.axvline(t, color="k", lw=0.8, ls=":")
        small_title(ax_match, "Element-wise path match (green = exact cell)")

        draw_belief(ax_s, world, r.gammas[t], f"HMM smoothing posterior, t={t}", r.gt[t],
                    r.est["HMM smoothing"][t])
        draw_belief(ax_p, world, r.pf.hist[t], f"PF belief ({r.pf.n_particles} particles), t={t}", r.gt[t],
                    r.est["Particle filter"][t], cmap="magma")
        self.finish_draw()


# --------------------------------------------------------------------------- #
#  Case 2: particle-filter scaling
# --------------------------------------------------------------------------- #
class Case2Tab(BaseTab):
    TITLE = "Case 2: PF Scaling"
    GRID = 30
    SWEEP_COUNTS = [1000, 2000, 5000, 10000, 20000, 50000, 100000]

    def build_controls(self):
        self.add_header("Large grid (default 30x30, up to 100x100)\nParticle-filter scaling and limits")
        self.grid_var, _ = self.add_slider("Grid size (N x N)", 10, 100, self.GRID, on_release=self.new_map)
        self.np_var, _ = self.add_slider("Particles", 1000, 100000, 1000, res=1000)
        self.steps_var, _ = self.add_slider("Time steps", 20, 150, 60)
        self.eps_var, _ = self.add_slider("Sensor noise epsilon", 0.05, 0.30, 0.20, res=0.01)
        self.move_var, _ = self.add_slider("Movement noise (P of not moving)", 0.0, 0.5, 0.10, res=0.01)
        self.trials_var, _ = self.add_slider("Sweep trials per size", 1, 5, 3)
        self.seed_var = self.add_seed()
        self.add_button("New map + run", self.new_map)
        self.add_button("Run PF (current particle count)", self.run)
        self.add_button("Scaling sweep 1k -> 100k", self.sweep)
        self.view_var, self.view_sc = self.add_slider("View belief at step t", 0, 59, 0,
                                                      on_change=self.request_replot)
        self.sweep_res = None

    def first_run(self):
        self.new_map()

    def new_map(self):
        self.busy("Generating connected map ...")
        g = self.grid_var.get()
        self.world = GridWorld.random(g, g, rng=np.random.default_rng(self.get_seed()))
        self.sweep_res = None
        self.has_result = False
        self.run()

    def scenario(self):
        world, seed = self.world, self.get_seed()
        steps, eps = self.steps_var.get(), self.eps_var.get()
        world.stay = self.move_var.get()
        rng = np.random.default_rng(seed + 1)
        gt = world.simulate(steps, rng)
        obs = world.observe(gt, eps, rng)
        liks = world.likelihood_many(obs, eps)
        return gt, liks

    def run(self):
        if self.world is None:
            return self.new_map()
        world, seed = self.world, self.get_seed()
        n_part = self.np_var.get()
        self.busy(f"Running exact HMM filter and PF with {n_part} particles ...")
        gt, liks = self.scenario()
        alphas = hmm_forward(world, liks)
        pf = run_particle_filter(world, liks, n_part, np.random.default_rng(seed + 2))
        key = (seed, self.steps_var.get(), round(self.eps_var.get(), 3), round(world.stay, 3), world.rows)
        if self.sweep_res is not None and self.sweep_res["key"] != key:
            self.sweep_res = None
        self.res = SimpleNamespace(gt=gt, liks=liks, alphas=alphas, pf=pf, steps=len(gt),
                                   exact_est=alphas.argmax(1), key=key, stay=world.stay)
        self.m_pf = path_metrics(world, gt, pf.est)
        self.m_ex = path_metrics(world, gt, self.res.exact_est)
        self.has_result = True
        self.configure_view_slider(self.view_sc, self.view_var, len(gt))
        self.replot()
        self.write_report()
        self.idle("Done")

    def sweep(self):
        if not self.has_result:
            self.run()
        world, seed, r = self.world, self.get_seed(), self.res
        world.stay = r.stay
        trials = self.trials_var.get()
        out = {"counts": [], "err": [], "err_std": [], "tv": [], "ms_step": [], "ess": [], "key": r.key}
        for count in self.SWEEP_COUNTS:
            self.busy(f"Sweep: {count} particles x {trials} trial(s) ...")
            errs, tvs, ms, esss = [], [], [], []
            for k in range(trials):
                pf = run_particle_filter(world, r.liks, count, np.random.default_rng(seed * 100 + k + 5))
                errs.append(world.manhattan(r.gt, pf.est).mean())
                tvs.append(0.5 * np.abs(pf.hist - r.alphas).sum(axis=1).mean())
                ms.append(1000 * pf.elapsed / r.steps)
                esss.append(pf.ess.mean() / count)
            out["counts"].append(count)
            out["err"].append(np.mean(errs))
            out["err_std"].append(np.std(errs))
            out["tv"].append(np.mean(tvs))
            out["ms_step"].append(np.mean(ms))
            out["ess"].append(np.mean(esss))
        self.sweep_res = out
        self.replot()
        self.write_report()
        self.idle("Sweep finished")

    def write_report(self):
        w, r, pf = self.world, self.res, self.res.pf
        mem = pf.n_particles * (8 + 8 + 8) / 1e6
        lines = [f"{w.rows}x{w.cols} grid, {w.n} free cells, steps={r.steps}, eps={self.eps_var.get():.2f}, move noise={r.stay:.2f}",
                 f"PF with {pf.n_particles} particles: mean |err| {self.m_pf.mean_err:.2f}, exact-match "
                 f"{100 * self.m_pf.accuracy:.1f}%, final |err| {self.m_pf.final_err:.0f}, "
                 f"{1000 * pf.elapsed / r.steps:.2f} ms/step, mean ESS {pf.ess.mean():.0f} "
                 f"({100 * pf.ess.mean() / pf.n_particles:.0f}% of N), ~{mem:.1f} MB working arrays",
                 f"Exact HMM filter (reference): mean |err| {self.m_ex.mean_err:.2f}, exact-match "
                 f"{100 * self.m_ex.accuracy:.1f}%  (dense {w.n}x{w.n} transition matrix)"]
        sw = self.sweep_res
        if sw is not None:
            lines += ["", f"{'particles':>10}{'mean |err|':>12}{'+/- std':>9}{'TV to exact':>13}"
                          f"{'ms/step':>10}{'ESS/N':>8}"]
            for i, n in enumerate(sw["counts"]):
                lines.append(f"{n:>10}{sw['err'][i]:>12.2f}{sw['err_std'][i]:>9.2f}{sw['tv'][i]:>13.3f}"
                             f"{sw['ms_step'][i]:>10.2f}{100 * sw['ess'][i]:>7.0f}%")
        else:
            lines += ["", "Press 'Scaling sweep' to measure error and runtime from 1,000 to 100,000 particles."]
        self.set_report("\n".join(lines))

    def replot(self):
        world, r = self.world, self.res
        t = min(self.view_var.get(), r.steps - 1)
        self.clear_fig()
        gs = self.fig.add_gridspec(2, 3)
        ax_pf = self.fig.add_subplot(gs[0, 0])
        ax_ex = self.fig.add_subplot(gs[0, 1])
        ax_err = self.fig.add_subplot(gs[0, 2])
        ax_ess = self.fig.add_subplot(gs[1, 0])
        ax_sw = self.fig.add_subplot(gs[1, 1])
        ax_rt = self.fig.add_subplot(gs[1, 2])

        draw_belief(ax_pf, world, r.pf.hist[t], f"PF belief, {r.pf.n_particles} particles, t={t}", r.gt[t],
                    r.pf.est[t], cmap="magma")
        draw_belief(ax_ex, world, r.alphas[t], f"Exact HMM belief (reference), t={t}", r.gt[t],
                    r.exact_est[t])
        steps_axis = np.arange(r.steps)
        ax_err.plot(steps_axis, self.m_pf.err, color=C_PF, lw=1.4, label=f"PF ({r.pf.n_particles})")
        ax_err.plot(steps_axis, self.m_ex.err, color=C_SMOOTH, lw=1.2, label="exact HMM filter")
        ax_err.axvline(t, color="k", lw=0.8, ls=":")
        ax_err.set_xlabel("time step", fontsize=8)
        ax_err.set_ylabel("Manhattan error", fontsize=8)
        ax_err.tick_params(labelsize=7)
        ax_err.legend(fontsize=7)
        small_title(ax_err, "Error curve")

        ax_ess.plot(steps_axis, 100 * r.pf.ess / r.pf.n_particles, color="#9467bd", lw=1.3)
        ax_ess.set_ylim(0, 105)
        ax_ess.set_xlabel("time step", fontsize=8)
        ax_ess.set_ylabel("ESS / N  (%)", fontsize=8)
        ax_ess.tick_params(labelsize=7)
        small_title(ax_ess, "Effective sample size (before resampling)")

        sw = self.sweep_res
        if sw is None:
            for ax, txt in ((ax_sw, "accuracy vs particle count"), (ax_rt, "runtime vs particle count")):
                ax.text(0.5, 0.5, "Run 'Scaling sweep'\nto fill this panel", ha="center", va="center",
                        fontsize=9, color="#777", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                small_title(ax, txt)
        else:
            cnt = np.array(sw["counts"])
            ax_sw.errorbar(cnt, sw["err"], yerr=sw["err_std"], color=C_PF, marker="o", ms=4, lw=1.3,
                           capsize=2, label="mean |err|")
            ax_sw.axhline(self.m_ex.mean_err, color=C_SMOOTH, ls="--", lw=1, label="exact filter")
            ax_sw.set_xscale("log")
            ax_sw.set_xlabel("particles", fontsize=8)
            ax_sw.set_ylabel("mean Manhattan error", fontsize=8, color=C_PF)
            ax_sw.tick_params(labelsize=7)
            ax_tv = ax_sw.twinx()
            ax_tv.plot(cnt, sw["tv"], color="#ff7f0e", marker="s", ms=3, lw=1.1, ls="--")
            ax_tv.set_ylabel("TV distance to exact belief", fontsize=8, color="#ff7f0e")
            ax_tv.tick_params(labelsize=7)
            ax_sw.legend(fontsize=7, loc="upper center")
            small_title(ax_sw, "Accuracy vs particle count")
            ax_rt.loglog(cnt, sw["ms_step"], color="#17becf", marker="o", ms=4, lw=1.3)
            ax_rt.set_xlabel("particles", fontsize=8)
            ax_rt.set_ylabel("ms per filter step", fontsize=8)
            ax_rt.tick_params(labelsize=7)
            ax_rt.grid(True, which="both", color="#e0e0e0", lw=0.4)
            small_title(ax_rt, "Runtime scaling (cost/accuracy trade-off)")
        self.finish_draw()


# --------------------------------------------------------------------------- #
#  Case 3: particle filter vs grid-mapped Kalman filter
# --------------------------------------------------------------------------- #
class Case3Tab(BaseTab):
    TITLE = "Case 3: Kalman vs PF"

    def build_controls(self):
        self.add_header("Particle filter vs grid-mapped\n(discrete) Kalman filter")
        self.rows_var, _ = self.add_slider("Grid rows", 4, 100, 10, on_release=self.new_map)
        self.cols_var, _ = self.add_slider("Grid columns", 4, 100, 10, on_release=self.new_map)
        self.steps_var, _ = self.add_slider("Time steps", 10, 150, 50)
        self.eps_var, _ = self.add_slider("Sensor noise epsilon", 0.05, 0.30, 0.20, res=0.01)
        self.move_var, _ = self.add_slider("Movement noise (P of not moving)", 0.0, 0.5, 0.10, res=0.01)
        self.np_var, _ = self.add_slider("PF particles", 100, 5000, 1000, res=100)
        self.trials_var, _ = self.add_slider("Monte-Carlo trials", 1, 50, 10)
        self.seed_var = self.add_seed()
        self.add_button("New random map", self.new_map)
        self.add_button("Run comparison", self.run)
        self.view_var, self.view_sc = self.add_slider("View belief at step t", 0, 49, 0,
                                                      on_change=self.request_replot)

    def first_run(self):
        self.new_map()

    def new_map(self):
        rows, cols = self.rows_var.get(), self.cols_var.get()
        self.busy("Generating connected map ...")
        self.world = GridWorld.random(rows, cols, rng=np.random.default_rng(self.get_seed() * 17 + rows * 53 + cols))
        self.has_result = False
        self.run()

    def run(self):
        if self.world is None:
            return self.new_map()
        world, seed = self.world, self.get_seed()
        steps, eps, n_part, trials = (self.steps_var.get(), self.eps_var.get(), self.np_var.get(),
                                      self.trials_var.get())
        world.stay = stay = self.move_var.get()
        kf = GridKalmanFilter(world)
        err_pf, err_kf, acc_pf, acc_kf, t_pf, t_kf = [], [], [], [], [], []
        first = None
        for k in range(trials):
            self.busy(f"Trial {k + 1}/{trials} ...")
            rng = np.random.default_rng(seed * 1000 + k + 1)
            gt = world.simulate(steps, rng)
            obs = world.observe(gt, eps, rng)
            liks = world.likelihood_many(obs, eps)
            pf = run_particle_filter(world, liks, n_part, np.random.default_rng(seed * 1000 + k + 501),
                                     record_hist=(k == 0))
            kres = kf.run(liks)
            e_pf, e_kf = world.manhattan(gt, pf.est), world.manhattan(gt, kres.est)
            err_pf.append(e_pf)
            err_kf.append(e_kf)
            acc_pf.append((e_pf == 0).mean())
            acc_kf.append((e_kf == 0).mean())
            t_pf.append(pf.elapsed)
            t_kf.append(kres.elapsed)
            if k == 0:
                first = SimpleNamespace(gt=gt, pf=pf, kf=kres)
        self.res = SimpleNamespace(first=first, err_pf=np.array(err_pf), err_kf=np.array(err_kf),
                                   acc_pf=np.array(acc_pf), acc_kf=np.array(acc_kf), steps=steps,
                                   t_pf=np.mean(t_pf), t_kf=np.mean(t_kf), trials=trials, n_part=n_part,
                                   eps=eps, Q=kf.Q, stay=stay)
        self.has_result = True
        self.configure_view_slider(self.view_sc, self.view_var, steps)
        self.replot()
        self.write_report()
        self.idle("Done")

    def write_report(self):
        r, w = self.res, self.world
        lines = [f"{w.rows}x{w.cols} grid, {w.n} free cells | steps={r.steps} eps={r.eps:.2f} move noise={r.stay:.2f} | "
                 f"{r.trials} Monte-Carlo trial(s) | PF particles={r.n_part}",
                 f"Kalman model: x_t = x_(t-1) + w, Q=diag({r.Q[0, 0]:.2f},{r.Q[1, 1]:.2f}); measurement = moment-matched "
                 "likelihood map (pseudo-position); posterior mapped onto free cells", "",
                 f"{'method':<22}{'mean |err|':>11}{'std over trials':>17}{'exact-cell %':>14}{'runtime/run':>13}"]
        for name, e, a, t in (("Particle filter", r.err_pf, r.acc_pf, r.t_pf),
                              ("Grid-mapped Kalman", r.err_kf, r.acc_kf, r.t_kf)):
            per_trial = e.mean(axis=1)
            lines.append(f"{name:<22}{e.mean():>11.2f}{per_trial.std():>17.2f}{100 * a.mean():>13.1f}%"
                         f"{1000 * t:>10.1f} ms")
        wins = (r.err_pf.mean(axis=1) < r.err_kf.mean(axis=1)).sum()
        lines += ["", f"PF has the lower mean error in {wins}/{r.trials} trials. The sensor model is discrete and "
                      "multi-modal, so a single Gaussian cannot represent several candidate cells."]
        self.set_report("\n".join(lines))

    def replot(self):
        world, r = self.world, self.res
        f = r.first
        t = min(self.view_var.get(), r.steps - 1)
        self.clear_fig()
        gs = self.fig.add_gridspec(2, 3)
        ax_map = self.fig.add_subplot(gs[0, 0])
        ax_err = self.fig.add_subplot(gs[0, 1])
        ax_mc = self.fig.add_subplot(gs[0, 2])
        ax_pf = self.fig.add_subplot(gs[1, 0])
        ax_kf = self.fig.add_subplot(gs[1, 1])
        ax_box = self.fig.add_subplot(gs[1, 2])

        draw_map(ax_map, world)
        draw_path(ax_map, world, f.gt, C_GT, "ground truth", 0.0, lw=2.2)
        draw_path(ax_map, world, f.pf.est, C_PF, "particle filter", -0.12, ls=":")
        draw_path(ax_map, world, f.kf.est, C_KF, "grid-mapped Kalman", 0.12, ls="--")
        ax_map.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3)
        small_title(ax_map, "Trial 1: ground truth vs estimates")

        steps_axis = np.arange(r.steps)
        ax_err.plot(steps_axis, r.err_pf[0], color=C_PF, lw=1.4, label="particle filter")
        ax_err.plot(steps_axis, r.err_kf[0], color=C_KF, lw=1.4, label="grid-mapped Kalman")
        ax_err.axvline(t, color="k", lw=0.8, ls=":")
        ax_err.set_xlabel("time step", fontsize=8)
        ax_err.set_ylabel("Manhattan distance error", fontsize=8)
        ax_err.tick_params(labelsize=7)
        ax_err.legend(fontsize=7)
        small_title(ax_err, "Manhattan tracking error, trial 1")

        for e, color, name in ((r.err_pf, C_PF, "PF"), (r.err_kf, C_KF, "Kalman")):
            mu, sd = e.mean(axis=0), e.std(axis=0)
            ax_mc.plot(steps_axis, mu, color=color, lw=1.6, label=f"{name} mean")
            ax_mc.fill_between(steps_axis, np.maximum(mu - sd, 0), mu + sd, color=color, alpha=0.15)
        ax_mc.set_xlabel("time step", fontsize=8)
        ax_mc.set_ylabel("Manhattan error", fontsize=8)
        ax_mc.tick_params(labelsize=7)
        ax_mc.legend(fontsize=7)
        small_title(ax_mc, f"Mean +/- std over {r.trials} trial(s)")

        draw_belief(ax_pf, world, f.pf.hist[t], f"PF belief ({r.n_part} particles), t={t}", f.gt[t],
                    f.pf.est[t], cmap="magma")
        draw_belief(ax_kf, world, f.kf.hist[t], f"Kalman belief on grid, t={t}", f.gt[t], f.kf.est[t],
                    cmap="viridis")
        P = f.kf.covs[t][np.ix_([1, 0], [1, 0])]                   # (row, col) -> (x=col, y=row)
        vals, vecs = np.linalg.eigh(P)
        vals = np.maximum(vals, 1e-9)
        m = f.kf.means[t]
        ax_kf.add_patch(Ellipse((m[1], m[0]), 4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0]),
                                angle=np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])), fill=False,
                                ec="white", lw=1.4, ls="--"))
        ax_kf.plot(m[1], m[0], "+", color="white", ms=9, mew=1.5)

        a, b = r.err_pf.mean(axis=1), r.err_kf.mean(axis=1)
        ax_box.boxplot([a, b], widths=0.55)
        ax_box.set_xticklabels(["Particle\nfilter", "Grid Kalman"], fontsize=8)
        ax_box.set_ylabel("per-trial mean error", fontsize=8)
        ax_box.tick_params(labelsize=7)
        small_title(ax_box, "Error distribution over trials")
        self.finish_draw()


# --------------------------------------------------------------------------- #
#  Case 4: scalable multi-agent particle filtering with anonymous measurements
# --------------------------------------------------------------------------- #
class Case4Tab(BaseTab):
    TITLE = "Case 4: Multi-Agent PF"
    ALGOS = MULTI_ALGOS
    SHORT = ("SMC-PHD", "Joint PF")

    def build_controls(self):
        self.add_header("Variable grid, N >= 2 agents\nanonymous sensor readings")
        self.rows_var, _ = self.add_slider("Grid rows", 4, 200, 30, on_release=self.new_map)
        self.cols_var, _ = self.add_slider("Grid columns", 4, 200, 30, on_release=self.new_map)
        self.agents_var, _ = self.add_slider("Number of agents N", 2, 12, 3)
        self.steps_var, _ = self.add_slider("Time steps", 10, 400, 150)
        self.eps_var, _ = self.add_slider("Sensor noise epsilon (sensor model)", 0.01, 0.45, 0.10, res=0.01)
        self.move_var, _ = self.add_slider("Movement noise (motion model, P of not moving)", 0.0, 0.9, 0.10, res=0.01)
        self.tol_var, _ = self.add_slider("Accuracy tolerance (cells; 0 = exact cell)", 0, 5, 1)
        self.np_var, _ = self.add_slider("Particles per agent", 100, 10000, 2000, res=100)
        ttk.Label(self.ctrl, text="Agent path scenario").pack(anchor="w", pady=(6, 0))
        self.scn_var = tk.StringVar(value=SCENARIOS[0])
        cb0 = ttk.Combobox(self.ctrl, values=SCENARIOS, textvariable=self.scn_var, state="readonly", width=32)
        cb0.pack(anchor="w")
        cb0.bind("<<ComboboxSelected>>", lambda e: self.safe(self.run))
        ttk.Label(self.ctrl, text="Filter").pack(anchor="w", pady=(6, 0))
        self.algo_var = tk.StringVar(value=self.ALGOS[0])
        cb = ttk.Combobox(self.ctrl, values=self.ALGOS, textvariable=self.algo_var, state="readonly", width=32)
        cb.pack(anchor="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self.safe(self.run))
        self.seed_var = self.add_seed()
        self.add_button("New random map", self.new_map)
        self.add_button("Run filter", self.run)
        self.view_var, self.view_sc = self.add_slider("View belief at step t", 0, 39, 0,
                                                      on_change=self.request_replot)
        ttk.Separator(self.ctrl).pack(fill="x", pady=(12, 4))
        self.add_header("Sweep (capacity / noise tolerance)\n(uses the settings above)")
        ttk.Label(self.ctrl, text="Sweep variable").pack(anchor="w", pady=(6, 0))
        self.sweepvar_var = tk.StringVar(value=SWEEP_VARS[0])
        ttk.Combobox(self.ctrl, values=SWEEP_VARS, textvariable=self.sweepvar_var, state="readonly",
                     width=32).pack(anchor="w")
        self.nmax_var, _ = self.add_slider("Max agents N max", 3, 12, 8)
        self.trials_var, _ = self.add_slider("Monte-Carlo trials per N", 2, 40, 8)
        self.thr_var, _ = self.add_slider("Capacity threshold (% agents within tolerance)", 10, 99, 50)
        self.skill_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.ctrl, text="Capacity uses accuracy ABOVE CHANCE", variable=self.skill_var).pack(anchor="w", pady=(6, 0))
        self.both_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.ctrl, text="Sweep both filters", variable=self.both_var).pack(anchor="w", pady=(6, 0))
        self.add_button("Run sweep", self.sweep)
        self.results, self.scenario_key, self.scn, self._jump_to = {}, None, None, None
        self.sweep_res, self.mode = None, "scenario"

    def first_run(self):
        self.new_map()

    def new_map(self):
        rows, cols = self.rows_var.get(), self.cols_var.get()
        self.busy("Generating connected map ...")
        self.world = GridWorld.random(rows, cols, rng=np.random.default_rng(self.get_seed() * 13 + rows * 71 + cols))
        self.has_result = False
        self.results, self.scenario_key, self.sweep_res = {}, None, None
        self.run()

    def make_scenario(self):
        world, seed = self.world, self.get_seed()
        N, steps, eps = self.agents_var.get(), self.steps_var.get(), self.eps_var.get()
        name = self.scn_var.get()
        key = (id(world), N, steps, round(eps, 3), seed, name, round(world.stay, 3))
        if key == self.scenario_key:
            return
        self.scn = simulate_multi(world, name, N, steps, eps, seed)
        self.scenario_key = key
        self.results = {}
        stats = self.scn.stats
        hit = np.flatnonzero(stats.colocated)
        if not len(hit):
            hit = np.flatnonzero(stats.close)
        self._jump_to = int(hit[0]) if len(hit) else None                # show the first overlap in the belief panels

    def run(self):
        if self.world is None:
            return self.new_map()
        global ACC_TOL
        ACC_TOL = self.tol_var.get()
        world, seed = self.world, self.get_seed()
        world.stay = self.move_var.get()
        self.make_scenario()
        scn = self.scn
        algo = self.algo_var.get()
        self.busy(f"Running {algo} with {scn.N} agents ...")
        self.results[algo] = run_multi_filter(world, self.ALGOS.index(algo), scn, self.np_var.get(), seed)
        self.mode = "scenario"
        self.has_result = True
        self.configure_view_slider(self.view_sc, self.view_var, scn.steps)
        if self._jump_to is not None:
            self.view_var.set(min(self._jump_to, scn.steps - 1))
            self._jump_to = None
        self.replot()
        self.write_report()
        self.idle("Done")

    # -- capacity / noise sweep ---------------------------------------------- #
    def sweep(self):
        global ACC_TOL
        if self.world is None:
            return self.new_map()
        world, seed = self.world, self.get_seed()
        ACC_TOL = self.tol_var.get()
        move0, eps0, N0 = self.move_var.get(), self.eps_var.get(), self.agents_var.get()
        steps, per_agent, name = self.steps_var.get(), self.np_var.get(), self.scn_var.get()
        nmax, trials, thr = self.nmax_var.get(), self.trials_var.get(), self.thr_var.get()
        var = self.sweepvar_var.get()
        if var == SWEEP_VARS[0]:
            xs = list(range(2, nmax + 1))
            pts = [(N, eps0, move0) for N in xs]
            fixed = f"eps={eps0:.2f}, move noise={move0:.2f}"
        elif var == SWEEP_VARS[1]:
            xs = [round(float(v), 3) for v in np.linspace(0.02, 0.40, 9)]
            pts = [(N0, e, move0) for e in xs]
            fixed = f"N={N0} agents, move noise={move0:.2f}"
        else:
            xs = [round(float(v), 2) for v in np.linspace(0.0, 0.8, 9)]
            pts = [(N0, eps0, m) for m in xs]
            fixed = f"N={N0} agents, eps={eps0:.2f}"
        algos = list(range(len(self.ALGOS))) if self.both_var.get() else [self.ALGOS.index(self.algo_var.get())]
        data = {a: [[] for _ in xs] for a in algos}
        chance, ref = [], []
        brng = np.random.default_rng(seed + 99)
        try:
            for i, (N, eps, mv) in enumerate(pts):
                world.stay = mv                                   # motion model of truth AND filters
                for k in range(trials):
                    self.busy(f"Sweep ({var}): point {i + 1}/{len(xs)}, trial {k + 1}/{trials} ...")
                    sd = seed * 10007 + i * 101 + k
                    scn = simulate_multi(world, name, N, steps, eps, sd)    # same scenario for both filters
                    for a in algos:
                        res = run_multi_filter(world, a, scn, per_agent, sd)
                        m = trial_metrics(res.err, res.elapsed, res.assoc_ok)
                        m.overlap = float(scn.stats.close.mean())
                        data[a][i].append(m)
                self.busy("Sweep: chance and single-agent references ...")
                chance.append(chance_baseline(world, N, brng))
                ref.append(single_agent_reference(world, steps, eps, max(trials, 10), seed))
        finally:
            world.stay = move0
        self.sweep_res = SimpleNamespace(data=data, xs=xs, pts=pts, var=var, algos=algos, trials=trials, thr=thr,
                                         steps=steps, chance=chance, ref=ref, fixed=fixed, tol=ACC_TOL,
                                         name=name, per_agent=per_agent, grid=(world.rows, world.cols),
                                         free=world.n, N0=N0, skill=self.skill_var.get())
        self.mode = "sweep"
        self.has_result = True
        self.replot()
        self.write_sweep_report()
        self.idle("Sweep finished")

    def xlabel(self):
        return ("number of agents N", "sensor noise epsilon", "movement noise P(not moving)")[
            SWEEP_VARS.index(self.sweep_res.var)]

    def capacity(self, a):
        """Index of the largest sweep value such that the mean per-agent accuracy is >= threshold for every
        value up to it (-1 = none).  Larger N / more noise are harder, so the sweep is read from the easy end."""
        sw, cap = self.sweep_res, -1
        for i in range(len(sw.xs)):
            if self.metric(a, i) >= sw.thr:
                cap = i
            else:
                break
        return cap

    def metric_exc(self, a, i):
        sw = self.sweep_res
        return 100 * excess_over_chance(np.mean([m.acc for m in sw.data[a][i]]), sw.chance[i].acc)

    def metric(self, a, i):
        """The number compared with the threshold at sweep point i (percent)."""
        sw = self.sweep_res
        acc = np.mean([m.acc for m in sw.data[a][i]])
        return 100 * (excess_over_chance(acc, sw.chance[i].acc) if sw.skill else acc)

    def capacity_detail(self, a):
        """Headline numbers at the capacity point: accuracy +- 95 % CI, all-correct, lock-on, association."""
        sw, cap = self.sweep_res, self.capacity(a)
        i = cap if cap >= 0 else 0
        ms = sw.data[a][i]
        acc, ci = mean_ci([m.acc * 100 for m in ms])
        nxt = i + 1 if i + 1 < len(sw.xs) else None
        ch = sw.chance[i].acc
        return SimpleNamespace(cap=cap, i=i, x=sw.xs[i], acc=acc, ci=ci, chance=100 * ch,
                               exc=100 * excess_over_chance(acc / 100, ch), metric=self.metric(a, i),
                               allok=100 * np.mean([m.allok for m in ms]),
                               lock=100 * np.mean([m.locked for m in ms]),
                               assoc=100 * np.nanmean([m.assoc for m in ms]),
                               err=np.mean([m.mean_err for m in ms]),
                               next_acc=(self.metric(a, nxt) if nxt is not None else None),
                               next_x=(sw.xs[nxt] if nxt is not None else None))

    def headline(self):
        sw = self.sweep_res
        v = SWEEP_VARS.index(sw.var)
        tolw = f"within {sw.tol} cell{'s' if sw.tol != 1 else ''}" if sw.tol else "exact cell"
        fmt = (lambda x: f"{x:d}", lambda x: f"{x:.2f}", lambda x: f"{x:.2f}")[v]
        what = ("MAX N = {} agents", "MAX sensor noise eps = {}", "MAX movement noise = {}")[v]
        nxt = ("N", "eps", "move")[v]
        out = []
        for a in sw.algos:
            d = self.capacity_detail(a)
            who = self.SHORT[a]
            if d.cap >= 0:
                s = (f"{who}: {what.format(fmt(d.x))}  |  accuracy {d.acc:.0f}% +-{d.ci:.0f} (chance {d.chance:.0f}%, "
                     f"above chance {d.exc:.0f}%)  |  all-correct "
                     f"{d.allok:.0f}%  |  association {d.assoc:.0f}%  |  locked {d.lock:.0f}%")
                if d.next_acc is not None:
                    s += f"  ({nxt}={fmt(d.next_x)}: {d.next_acc:.0f}%)"
            else:
                s = (f"{who}: below the {sw.thr}% threshold already at {nxt} = {fmt(d.x)} "
                     f"(accuracy {d.acc:.0f}% +-{d.ci:.0f}, chance {d.chance:.0f}%, above chance {d.exc:.0f}%, "
                     f"association {d.assoc:.0f}%)")
            out.append(s)
        span = (f"N = 2..{sw.xs[-1]} agents", f"eps = {sw.xs[0]}..{sw.xs[-1]}",
                f"move noise = {sw.xs[0]}..{sw.xs[-1]}")[v]
        return (f"{sw.grid[0]}x{sw.grid[1]} grid ({sw.free} free cells) | sweep: {span} | fixed: {sw.fixed} | "
                f"accuracy = agent {tolw} | threshold {sw.thr}% on "
                f"{'accuracy ABOVE CHANCE' if sw.skill else 'raw accuracy'} | {sw.trials} trials/point\n" + "\n".join(out))

    def write_sweep_report(self):
        sw = self.sweep_res
        tolw = f"within {sw.tol} cell(s)" if sw.tol else "on the exact cell"
        lines = [self.headline(), "",
                 f"{sw.name} | steps={sw.steps} | {sw.per_agent} particles/agent | sweep variable: {sw.var}",
                 f"per-agent accuracy = share of agent-steps {tolw} (Manhattan) in the 2nd half of the run | "
                 f"all-correct = share of steps with EVERY agent {tolw} | "
                 f"locked = mean error <= {LOCK_ERR:g} cells for {LOCK_WIN} consecutive steps", ""]
        lines.append(f"Reference (one identified agent, exact HMM): {100 * sw.ref[0].acc:.0f}% at the first point, "
                     f"{100 * sw.ref[-1].acc:.0f}% at the last | random guessing: {100 * sw.chance[0].acc:.0f}% "
                     f"-> {100 * sw.chance[-1].acc:.0f}%.")
        for a in sw.algos:
            stds = [np.std([m.acc for m in sw.data[a][i]], ddof=1) * 100 for i in range(len(sw.xs))
                    if sw.trials > 1]
            lines.append(f"{self.SHORT[a]:<8} typical trial-to-trial std of per-agent accuracy: "
                         f"{np.mean(stds) if stds else float('nan'):.0f} points")
        lines += ["", "Individual trials are the dots: when they split into 'locked' (high) and 'lost' (low) the "
                      "mean alone is misleading; look at the lock-on rate and the spread, not one run."]
        self.set_report("\n".join(lines))

    def replot_sweep(self):
        sw = self.sweep_res
        self.clear_fig()
        gs = self.fig.add_gridspec(2, 4, top=0.78, hspace=0.45, wspace=0.40)
        ax_acc, ax_all, ax_err, ax_as = (self.fig.add_subplot(gs[0, k]) for k in range(4))
        ax_lock, ax_rt, ax_tab = (self.fig.add_subplot(gs[1, k]) for k in range(3))
        self.fig.text(0.01, 0.985, self.headline(), va="top", ha="left", fontsize=9, family="monospace",
                      fontweight="bold", bbox=dict(boxstyle="round", fc="#fff8dc", ec="#b8860b"))
        X = np.array(sw.xs, float)
        idx = np.arange(len(X))
        dx = (X[1] - X[0]) if len(X) > 1 else 1.0
        step_x = max(1, int(np.ceil(len(X) / 6)))                      # at most ~6 readable x ticks
        colors = {0: C_PF, 1: C_SMOOTH}
        jit = np.random.default_rng(0)
        offs = {a: o * dx for a, o in zip(sw.algos, (-0.14, 0.14) if len(sw.algos) == 2 else (0.0,))}
        tolw = f"within {sw.tol} cell{'s' if sw.tol != 1 else ''}" if sw.tol else "on the exact cell"
        xl = self.xlabel()
        Narr = np.array([p[0] for p in sw.pts], float)
        for a in sw.algos:
            c, lab = colors[a], self.SHORT[a]
            for ax, attr, scale in ((ax_acc, "acc", 100), (ax_all, "allok", 100), (ax_err, "mean_err", 1),
                                    (ax_as, "assoc", 100)):
                vals = [[getattr(m, attr) * scale for m in sw.data[a][i]] for i in idx]
                mu = np.array([np.nanmean(v) for v in vals])
                ci = np.array([mean_ci(v)[1] for v in vals])
                ax.plot(X + offs[a], mu, "-o", color=c, ms=3.5, lw=1.6, label=lab)
                ax.fill_between(X + offs[a], mu - ci, mu + ci, color=c, alpha=0.18, lw=0)
                for x, v in zip(X, vals):
                    ax.plot(x + offs[a] + jit.uniform(-0.08 * dx, 0.08 * dx, len(v)), v, ".", color=c, ms=3,
                            alpha=0.35)
            exc = [100 * excess_over_chance(np.mean([m.acc for m in sw.data[a][i]]), sw.chance[i].acc) for i in idx]
            ax_acc.plot(X + offs[a], exc, "--", color=c, lw=1.3, label=f"{lab}: above chance")
            lock = [100 * np.mean([m.locked for m in sw.data[a][i]]) for i in idx]
            ax_lock.plot(X + offs[a], lock, "-o", color=c, ms=3.5, lw=1.6, label=f"{lab}: % trials locked")
            rt = [1000 * np.mean([m.time for m in sw.data[a][i]]) for i in idx]
            ax_rt.semilogy(X, rt, "-o", color=c, ms=3.5, lw=1.6, label=lab)
        ax_acc.axhline(sw.thr, color="k", ls="--", lw=0.8, label=f"threshold {sw.thr}%")
        ax_acc.plot(X, [100 * r.acc for r in sw.ref], "-.", color="k", lw=0.9, label="1 agent, exact HMM (ceiling)")
        ax_acc.plot(X, [100 * c.acc for c in sw.chance], ":", color="gray", lw=1.4, label="chance (random cells)")
        ax_all.plot(X, [100 * c.allok for c in sw.chance], ":", color="gray", lw=1.4, label="chance (random cells)")
        ax_err.plot(X, [c.mean_err for c in sw.chance], ":", color="gray", lw=1.4, label="chance (random cells)")
        ax_err.plot(X, [r.mean_err for r in sw.ref], "-.", color="k", lw=0.9, label="1 agent, exact HMM")
        ax_as.plot(X, 100.0 / Narr, ":", color="gray", lw=1.4, label="chance (1/N)")
        for ax, ttl, yl in ((ax_acc, f"Per-agent accuracy vs {xl.split(' (')[0]}", f"% agent-steps {tolw}"),
                            (ax_all, "All agents correct at the same time", f"% steps, every agent {tolw}"),
                            (ax_err, "Mean matched Manhattan error", "cells"),
                            (ax_as, "Data-association accuracy", "% readings assigned to right agent")):
            ax.set_xlabel(xl, fontsize=8)
            ax.set_ylabel(yl, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_xticks(X[::step_x])
            ax.legend(fontsize=6)
            small_title(ax, ttl)
        for ax in (ax_acc, ax_all, ax_as, ax_lock):
            ax.set_ylim(-3, 103)
        for a in sw.algos:                                   # mark the capacity point on the accuracy plot
            d = self.capacity_detail(a)
            if d.cap >= 0:
                ax_acc.axvline(d.x + offs[a], color=colors[a], ls="--", lw=1.0, alpha=0.8)
                ax_acc.annotate(f"max {d.x}", (d.x + offs[a], d.metric), fontsize=7, color=colors[a],
                                xytext=(3, 6), textcoords="offset points", fontweight="bold")
        ax_lock.set_xlabel(xl, fontsize=8)
        ax_lock.set_ylabel("% of trials that locked on", fontsize=8)
        ax_lock.tick_params(labelsize=7)
        ax_lock.set_xticks(X[::step_x])
        ax_tw = ax_lock.twinx()
        for a in sw.algos:
            med = [np.median([m.lock for m in sw.data[a][i]]) for i in idx]
            ax_tw.plot(X + offs[a], med, "--s", color=colors[a], ms=3, lw=1.0, alpha=0.8)
        ax_tw.set_ylabel("median lock step (dashed; = T if never)", fontsize=8)
        ax_tw.tick_params(labelsize=7)
        ax_lock.legend(fontsize=7, loc="lower left")
        small_title(ax_lock, "Lock-on rate and time")
        ax_rt.set_xlabel(xl, fontsize=8)
        ax_rt.set_ylabel("ms per run", fontsize=8)
        ax_rt.tick_params(labelsize=7)
        ax_rt.set_xticks(X[::step_x])
        ax_rt.legend(fontsize=7)
        ax_rt.grid(True, which="both", color="#e0e0e0", lw=0.4)
        small_title(ax_rt, "Runtime")

        ax_tab.axis("off")
        hdr = f"{('N', 'eps', 'move')[SWEEP_VARS.index(sw.var)]:<5}ovl%"
        for a in sw.algos:
            hdr += f" | {self.SHORT[a][:3]}:acc  exc all lock assoc"
        lines = ["Means over trials", hdr]
        for i, x in enumerate(sw.xs):
            ovl = 100 * np.mean([m.overlap for m in sw.data[sw.algos[0]][i]])
            row = f"{str(x):<5}{ovl:>4.0f}"
            for a in sw.algos:
                ms = sw.data[a][i]
                row += (f" |  {100 * np.mean([m.acc for m in ms]):>5.1f} {self.metric_exc(a, i):>4.0f} {100 * np.mean([m.allok for m in ms]):>4.0f}"
                        f" {100 * np.mean([m.locked for m in ms]):>4.0f} {100 * np.nanmean([m.assoc for m in ms]):>5.0f}")
            lines.append(row)
        lines += ["", "ovl% = steps with two agents within 1 cell", "acc = per-agent %, exc = above chance %, all = all-correct %,",
                  "lock = % trials locked on, assoc = % readings tied to the right agent"]
        ax_tab.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7, family="monospace",
                    transform=ax_tab.transAxes)
        small_title(ax_tab, f"Summary ({sw.trials} trials per point)")
        self.finish_draw()

    # -- reports / plots for a single scenario ------------------------------- #
    def write_report(self):
        w, s = self.world, self.scn
        st = s.stats
        lines = [f"{w.rows}x{w.cols} grid, {w.n} free cells | N={s.N} agents | steps={s.steps} | eps={s.eps:.2f} | "
                 f"move noise={s.stay:.2f}",
                 f"Scenario: {s.name} {s.note}".rstrip(),
                 f"Path overlap: {int(st.shared.sum())} cells lie on >=2 agents' paths | "
                 f"{int(st.colocated.sum())}/{s.steps} steps with two agents in the SAME cell | "
                 f"{int(st.close.sum())}/{s.steps} steps with agents within 1 cell",
                 "Each step the N readings are SHUFFLED (no reading is tied to an agent). Error = Manhattan "
                 "distance after optimal (Hungarian) matching of estimated cells to true agents.", "",
                 f"{'filter':<36}{'particles':>10}{'mean |err|':>12}{'overlap |err|':>15}{'elsewhere':>11}"
                 f"{'<=' + str(ACC_TOL) + ' cell %':>12}{'final |err|':>13}{'assoc %':>9}{'runtime':>10}"]
        for algo in self.ALGOS:
            if algo in self.results:
                r = self.results[algo]
                e = r.err.mean(axis=1)
                e_in = e[st.close].mean() if st.close.any() else float("nan")
                e_out = e[~st.close].mean() if (~st.close).any() else float("nan")
                lines.append(f"{algo:<36}{r.n_particles:>10}{r.err.mean():>12.2f}{e_in:>15.2f}{e_out:>11.2f}"
                             f"{100 * (r.err <= ACC_TOL).mean():>11.1f}%{r.err[-1].mean():>13.2f}"
                             f"{100 * r.assoc_ok.mean():>9.0f}{1000 * r.elapsed:>8.0f}ms")
        if s.N > 7:
            lines.append("(Joint PF uses sampled association weights for N > 7; exact permanent for N <= 7.)")
        lines.append("Run the other filter on the same seed/settings to compare it on the identical scenario.")
        self.set_report("\n".join(lines))

    def replot(self):
        if self.mode == "sweep" and self.sweep_res is not None:
            return self.replot_sweep()
        world, s = self.world, self.scn
        st = s.stats
        algo = self.algo_var.get()
        if algo not in self.results:
            algo = next(iter(self.results))
        r = self.results[algo]
        t = min(self.view_var.get(), s.steps - 1)
        N = s.N
        self.clear_fig()
        gs = self.fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
        ax_map = self.fig.add_subplot(gs[:, 0])
        ax_h = self.fig.add_subplot(gs[0, 1])
        ax_err = self.fig.add_subplot(gs[0, 2])
        ax_ag = self.fig.add_subplot(gs[1, 1])
        ax_txt = self.fig.add_subplot(gs[1, 2])

        colors = [AGENT_COLORS[i % len(AGENT_COLORS)] for i in range(N)]
        draw_map(ax_map, world)
        ov = np.zeros((world.rows, world.cols, 4))                       # cells on >= 2 agents' paths
        ov[world.cells[st.shared, 0], world.cells[st.shared, 1]] = (1.0, 0.835, 0.31, 0.55)
        ax_map.imshow(ov, interpolation="nearest")
        for i in range(N):
            draw_path(ax_map, world, s.truth[:, i], colors[i], None, offset=0.0, lw=1.1)
            ax_map.plot(*world.cells[s.truth[t, i]][::-1], "o", color=colors[i], ms=11 * world.mscale,
                        mec="black", mew=1.2)
            e = world.cells[r.est[t, r.match[t, i]]]
            tr = world.cells[s.truth[t, i]]
            ax_map.plot([tr[1], e[1]], [tr[0], e[0]], "--", color=colors[i], lw=1)
            ax_map.plot(e[1], e[0], "X", color=colors[i], ms=10 * world.mscale, mec="white", mew=0.9)
            ks = np.flatnonzero(s.perms[t] == i)[0]                       # reading that truly came from agent i
            ax_map.annotate(f"r{ks}", (tr[1], tr[0]), fontsize=7, color="black", fontweight="bold",
                            xytext=(5, -9), textcoords="offset points")
        ax_map.legend(handles=[Patch(fc=OVERLAP_COLOR, alpha=0.55,
                                     label=f"cells on >=2 paths ({int(st.shared.sum())})")],
                      fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.04))
        small_title(ax_map, f"{s.name.split(' (')[0]}: agents (o), {algo.split(' (')[0]} estimates (X), t={t}")

        draw_belief(ax_h, world, r.hist[t], f"Intensity (expected agents/cell), t={t}", s.truth[t], r.est[t],
                    cmap="magma")

        steps_axis = np.arange(s.steps)
        shade_runs(ax_err, st.close, label="agents within 1 cell")
        for name, c in zip(self.ALGOS, (C_PF, C_SMOOTH)):
            if name in self.results:
                ax_err.plot(steps_axis, self.results[name].err.mean(axis=1), color=c, lw=1.5,
                            label=name.split(" (")[0])
        ax_err.axvline(t, color="k", lw=0.8, ls=":")
        ax_err.set_xlabel("time step", fontsize=8)
        ax_err.set_ylabel("mean matched Manhattan error", fontsize=8)
        ax_err.tick_params(labelsize=7)
        ax_err.legend(fontsize=7)
        small_title(ax_err, "Set tracking error vs time (shaded = paths overlap)")

        shade_runs(ax_ag, st.close)
        for i in range(N):
            ax_ag.plot(steps_axis, r.err[:, i], color=colors[i], lw=1.0, label=f"agent {i}")
        ax_ag.axvline(t, color="k", lw=0.8, ls=":")
        ax_ag.set_xlabel("time step", fontsize=8)
        ax_ag.set_ylabel("Manhattan error", fontsize=8)
        ax_ag.tick_params(labelsize=7)
        if N <= 6:
            ax_ag.legend(fontsize=6, ncol=2)
        small_title(ax_ag, f"Per-agent error ({algo.split(' (')[0]})")

        ax_txt.axis("off")
        lines = [f"{world.rows}x{world.cols} grid | N={N} agents | t={t}  (bits {SENSOR_ORDER})",
                 "reading -> filter's estimate | true agent | ok?", ""]
        for k in range(min(N, 12)):
            src = s.perms[t, k]
            j = r.assign[t, k]
            ecell = tuple(int(v) for v in world.cells[r.est[t, j]])
            who = int(np.flatnonzero(r.match[t] == j)[0]) if (r.match[t] == j).any() else -1
            lines.append(f"r{k} {''.join(str(int(b)) for b in s.obs_sets[t, k])} -> est {ecell} (agent {who}) | "
                         f"true agent {src} {'OK' if r.assoc_ok[t, k] else 'WRONG'}")
        lines += ["", f"association correct at t: {int(r.assoc_ok[t].sum())}/{N}  |  whole run: "
                      f"{100 * r.assoc_ok.mean():.0f}%"]
        lines += ["", f"agents in the same cell: {'YES' if st.colocated[t] else 'no'} | "
                      f"within 1 cell: {'YES' if st.close[t] else 'no'}",
                  f"ESS = {r.ess[t]:.0f} / {r.n_particles}", f"mean |err| now: {r.err[t].mean():.2f}"]
        ax_txt.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8, family="monospace",
                    transform=ax_txt.transAxes)
        small_title(ax_txt, "Sensor data association (anonymous reading -> agent)")
        self.finish_draw()


# --------------------------------------------------------------------------- #
#  Application
# --------------------------------------------------------------------------- #
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Localization suite: HMM smoothing, particle filter, Kalman filter, multi-agent PF")
        self.geometry("1400x900")
        self.minsize(1100, 700)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)
        self.tabs = []
        for cls in (Case1Tab, Case2Tab, Case3Tab, Case4Tab):
            tab = cls(self.notebook)
            self.notebook.add(tab, text=cls.TITLE)
            self.tabs.append(tab)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab)
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(100, lambda: self.tabs[0].on_show())

    def _on_tab(self, _event=None):
        tab = self.nametowidget(self.notebook.select())
        tab.on_show()

    def _quit(self):
        self.quit()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()