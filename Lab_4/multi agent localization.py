"""
Lab 4 - Tracking Multiple Agents (data association) on the textbook 4x16 grid
==============================================================================
Two indistinguishable robots (A, B) walk shortest paths from a start to a goal
the SYSTEM does not know.  At every step the system only receives TWO 4-bit
sensor readings (N, E, S, W obstacle bits, each flipped w.p. eps_s) in an
unknown order -> the data-association ambiguity  omega_t in {x, y}:
    omega_x : e1 <- A, e2 <- B          omega_y : e1 <- B, e2 <- A

Joint HMM over (X_A, X_B)  (42 x 42 states):
    sensor : P(e1,e2 | xA,xB) = 1/2 [ P(e1|xA)P(e2|xB) + P(e1|xB)P(e2|xA) ]
             (omega marginalised with a uniform prior; no duplicate data)
    motion : robots independent, T_joint = T (x) T
             -> belief update is just  B' = T^T B T   (cheap, exact)
Inference : exact HMM filtering  OR  particle filter (default 3000 samples)  OR  Both
Smoothing : off / fixed-lag (T < t, keep a window) / full fixed-interval
Output    : ground-truth paths vs calculated paths (2 + 2 = 4 paths), belief
            heat-map, Manhattan error over time, path accuracy, hypothesis accuracy.
"""
from collections import deque
import tkinter as tk
from tkinter import ttk

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

# --------------------------------------------------------------------------
# 1. Map  (Chapter 4 - Beyond Classical Search, figure 4.18)   '#' = obstacle
# --------------------------------------------------------------------------
MAP = [
    "....#.....#...#.",
    "##..#.##.#.#.###",
    "#...#.##.....##.",
    "..#...#....#....",
]
H, W = 4, 16
FREE = [(r, c) for r in range(H) for c in range(W) if MAP[r][c] == "."]
N = len(FREE)                                   # 42 free cells
IDX = {p: i for i, p in enumerate(FREE)}
RC = np.array(FREE)
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]       # N, E, S, W
COL_A, COL_B = "#d62728", "#1f77b4"


def is_free(r, c):
    return 0 <= r < H and 0 <= c < W and MAP[r][c] == "."


# what a perfect sensor would report in every free cell: 1 = obstacle / wall
PERC = np.array([[0 if is_free(r + dr, c + dc) else 1 for dr, dc in DIRS]
                 for r, c in FREE])
NEI = [[IDX[(r + dr, c + dc)] for dr, dc in DIRS if is_free(r + dr, c + dc)]
       for r, c in FREE]
MAN = np.abs(RC[:, None, :] - RC[None, :, :]).sum(2)     # Manhattan distance


def _all_pairs():
    D = np.full((N, N), np.inf)
    for s in range(N):
        D[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in NEI[u]:
                if D[s, v] == np.inf:
                    D[s, v] = D[s, u] + 1
                    q.append(v)
    return D


D = _all_pairs()                                # graph (walking) distance


# --------------------------------------------------------------------------
# 2. Models
# --------------------------------------------------------------------------
def build_T(stay=0.15):
    """Filter's motion model.  The system knows neither start nor goal, so it
    cannot know the commanded direction: robot moves to a free neighbour
    uniformly, with a small 'stay' mass (robots parked at their goal)."""
    T = np.zeros((N, N))
    for i in range(N):
        n = len(NEI[i])
        if n == 0:
            T[i, i] = 1.0
            continue
        T[i, i] = stay
        for j in NEI[i]:
            T[i, j] = (1 - stay) / n
    return T


def lik(e, eps):
    """P(e | x = every cell): 4 independent bits, each flipped w.p. eps."""
    d = (PERC != np.asarray(e)[None, :]).sum(1)
    return (1 - eps) ** (4 - d) * eps ** d


def make_L(E1, E2, eps_s):
    """L_t[a,b] = P(e1,e2 | xA=a, xB=b) with omega marginalised."""
    Ls = []
    for e1, e2 in zip(E1, E2):
        l1, l2 = lik(e1, eps_s), lik(e2, eps_s)
        Ls.append(0.5 * (np.outer(l1, l2) + np.outer(l2, l1)))
    return Ls


# --------------------------------------------------------------------------
# 3. Ground-truth simulation
# --------------------------------------------------------------------------
def plan_path(s, g, rng):
    path, cur = [s], s
    while cur != g:
        cands = [v for v in NEI[cur] if D[v, g] == D[cur, g] - 1]
        cur = int(rng.choice(cands))
        path.append(cur)
    return path


CASES = ["1 - No overlapping",
         "2 - Crossover / overlapping",
         "3 - Near starts & goals (multiple crossovers)",
         "Custom (click the grid)"]


def make_scenario(case, rng, min_len=8):
    fallback = None
    for _ in range(30000):
        sA, gA, sB, gB = (int(x) for x in rng.integers(0, N, 4))
        if sA == sB or gA == gB:
            continue
        if not (np.isfinite(D[sA, gA]) and np.isfinite(D[sB, gB])):
            continue
        if D[sA, gA] < min_len or D[sB, gB] < min_len:
            continue
        pa, pb = plan_path(sA, gA, rng), plan_path(sB, gB, rng)
        shared = len(set(pa) & set(pb))
        sc = dict(sA=sA, gA=gA, sB=sB, gB=gB)
        fallback = fallback or sc
        if case == 0 and shared == 0:
            return sc
        if case == 1 and shared >= 1:
            return sc
        if case == 2 and MAN[sA, sB] <= 3 and MAN[gA, gB] <= 3 and shared >= 3:
            return sc
    return fallback


def move(cur, goal, eps_m, rng):
    """Intended step along a shortest path w.p. 1-eps_m, otherwise one of the
    other FREE neighbours with equal probability (obstacles never entered)."""
    if cur == goal:
        return cur
    best = [v for v in NEI[cur] if D[v, goal] == D[cur, goal] - 1]
    j = int(rng.choice(best))
    others = [v for v in NEI[cur] if v != j]
    if others and rng.random() < eps_m:
        return int(rng.choice(others))
    return j


def simulate(sc, eps_s, eps_m, rng, tmax=150):
    a, b = sc["sA"], sc["sB"]
    PA, PB = [a], [b]
    extra = 0
    while len(PA) < tmax:
        if a == sc["gA"] and b == sc["gB"]:
            extra += 1
            if extra > 3:
                break
        a = move(a, sc["gA"], eps_m, rng)
        b = move(b, sc["gB"], eps_m, rng)
        PA.append(a)
        PB.append(b)
    E1, E2, W = [], [], []
    for pa, pb in zip(PA, PB):
        ea = PERC[pa] ^ (rng.random(4) < eps_s).astype(int)
        eb = PERC[pb] ^ (rng.random(4) < eps_s).astype(int)
        if rng.random() < 0.5:
            E1.append(ea); E2.append(eb); W.append(0)      # omega_x
        else:
            E1.append(eb); E2.append(ea); W.append(1)      # omega_y
    return PA, PB, E1, E2, W


# --------------------------------------------------------------------------
# 4. Inference
# --------------------------------------------------------------------------
def hmm_filter(Ls, T):
    B = np.ones((N, N)) / N ** 2
    out = []
    for t, L in enumerate(Ls):
        if t > 0:
            B = T.T @ B @ T                        # predict (independent robots)
        B = B * L                                  # update
        B = B / B.sum()
        out.append(B)
    return out


def particle_filter(Ls, T, npart, seed):
    # Isolated RNG stream to prevent npart from scrambling the noise sequence
    rng = np.random.default_rng(seed)
    cum = np.cumsum(T, axis=1)
    a = rng.integers(0, N, npart)
    b = rng.integers(0, N, npart)

    def step(x):
        u = rng.random(len(x))
        return np.minimum((u[:, None] > cum[x]).sum(1), N - 1)

    out = []
    for t, L in enumerate(Ls):
        if t > 0:
            a, b = step(a), step(b)
        w = L[a, b]
        w = w / w.sum()
        hist = np.zeros((N, N))
        np.add.at(hist, (a, b), w)
        out.append(hist)
        idx = rng.choice(npart, npart, p=w)      # resample
        a, b = a[idx], b[idx]
    return out


def smooth(alphas, Ls, T, lag):
    """lag=None -> full fixed-interval smoothing, else fixed-lag window."""
    n = len(alphas)
    fl = [a + 1e-12 for a in alphas]
    norm = lambda M: M / M.sum()
    if lag is None:
        betas = [None] * n
        beta = np.ones((N, N))
        betas[-1] = beta
        for t in range(n - 2, -1, -1):
            beta = T @ (Ls[t + 1] * beta) @ T.T
            beta = beta / beta.sum()
            betas[t] = beta
        return [norm(fl[t] * betas[t]) for t in range(n)]
    out = []
    for k in range(n):
        end = min(k + lag, n - 1)
        beta = np.ones((N, N))
        for j in range(end - 1, k - 1, -1):
            beta = T @ (Ls[j + 1] * beta) @ T.T
            beta = beta / beta.sum()
        out.append(norm(fl[k] * beta))
    return out


def map_pair(M):
    """MAP *unordered* pair of cells (robots are indistinguishable)."""
    S = M + M.T
    np.fill_diagonal(S, np.diag(M))
    i = int(np.argmax(np.triu(S)))
    return divmod(i, N)


def estimate_tracks(beliefs):
    """MAP pair per step, labelled by temporal continuity (nearest track)."""
    tr = []
    for t, M in enumerate(beliefs):
        a, b = map_pair(M)
        if t:
            pa, pb = tr[-1]
            if MAN[a, pa] + MAN[b, pb] > MAN[b, pa] + MAN[a, pb]:
                a, b = b, a
        tr.append((a, b))
    return tr


def align(tracks, PA, PB):
    """Labels are unidentifiable -> pick the global permutation that best
    matches ground truth (used for scoring/plotting only)."""
    c_id = sum(MAN[a, ta] + MAN[b, tb] for (a, b), ta, tb in zip(tracks, PA, PB))
    c_sw = sum(MAN[b, ta] + MAN[a, tb] for (a, b), ta, tb in zip(tracks, PA, PB))
    return [(b, a) for a, b in tracks] if c_sw < c_id else tracks


def score(tracks, PA, PB, Ls_e, W):
    eA = np.array([MAN[a, t] for (a, _), t in zip(tracks, PA)])
    eB = np.array([MAN[b, t] for (_, b), t in zip(tracks, PB)])
    
    path_acc_A = (eA == 0).astype(float)
    path_acc_B = (eB == 0).astype(float)
    
    hyp_correct = []
    for (a, b), (l1, l2), w in zip(tracks, Ls_e, W):
        w_est = 0 if l1[a] * l2[b] >= l1[b] * l2[a] else 1
        hyp_correct.append(1.0 if w_est == w else 0.0)
    hyp_correct = np.array(hyp_correct)
    
    hit = np.mean((eA == 0) & (eB == 0))
    omega_acc_mean = np.mean(hyp_correct)
    
    return eA, eB, path_acc_A, path_acc_B, hyp_correct, hit, omega_acc_mean


# --------------------------------------------------------------------------
# 5. GUI
# --------------------------------------------------------------------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Lab 4 - Tracking multiple agents (HMM / particle filter)")
        root.geometry("1400x850")
        self.res = None
        self.custom = {}
        self.T = build_T()
        self._build_controls()
        self._build_plots()
        self.run()

    # ---- controls --------------------------------------------------------
    def _build_controls(self):
        f = ttk.Frame(self.root, padding=8)
        f.pack(side=tk.LEFT, fill=tk.Y)

        def lab(txt):
            ttk.Label(f, text=txt, font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(6, 0))

        lab("Test case")
        self.case = ttk.Combobox(f, values=CASES, state="readonly", width=34)
        self.case.current(0)
        self.case.pack(anchor="w")
        self.case.bind("<<ComboboxSelected>>", lambda e: self.run())

        row = ttk.Frame(f); row.pack(anchor="w", pady=2)
        ttk.Label(row, text="Seed").pack(side=tk.LEFT)
        self.seed = tk.IntVar(value=1)
        seed_spin = ttk.Spinbox(row, from_=0, to=99999, textvariable=self.seed, width=6)
        seed_spin.pack(side=tk.LEFT, padx=4)
        # Bind typing enter or clicking spinbox arrows to instantly execute run()
        seed_spin.bind("<Return>", lambda e: self.run())
        seed_spin.bind("<<Increment>>", lambda e: self.root.after(10, self.run))
        seed_spin.bind("<<Decrement>>", lambda e: self.root.after(10, self.run))

        ttk.Button(row, text="Random seed + run", command=self.rand_run).pack(side=tk.LEFT)

        lab("Custom start / goal (click on top-left grid)")
        self.setwhat = tk.StringVar(value="sA")
        for txt, v in [("A start", "sA"), ("A goal", "gA"), ("B start", "sB"), ("B goal", "gB")]:
            ttk.Radiobutton(f, text=txt, variable=self.setwhat, value=v).pack(anchor="w")

        lab("Sensor noise  eps_s")
        self.eps_s = tk.Scale(f, from_=0.02, to=0.40, resolution=0.01, orient=tk.HORIZONTAL, length=220)
        self.eps_s.set(0.20); self.eps_s.pack(anchor="w")
        lab("Motion noise  eps_m")
        self.eps_m = tk.Scale(f, from_=0.0, to=0.60, resolution=0.01, orient=tk.HORIZONTAL, length=220)
        self.eps_m.set(0.20); self.eps_m.pack(anchor="w")

        lab("Inference")
        self.method = tk.StringVar(value="hmm")
        ttk.Radiobutton(f, text="Exact HMM filtering", variable=self.method, value="hmm").pack(anchor="w")
        ttk.Radiobutton(f, text="Particle filter", variable=self.method, value="pf").pack(anchor="w")
        ttk.Radiobutton(f, text="Both (Compare HMM vs PF)", variable=self.method, value="both").pack(anchor="w")
        
        row = ttk.Frame(f); row.pack(anchor="w", pady=2)
        ttk.Label(row, text="particles").pack(side=tk.LEFT)
        self.npart = tk.IntVar(value=3000)
        ttk.Spinbox(row, from_=200, to=50000, increment=500, textvariable=self.npart, width=7).pack(side=tk.LEFT, padx=4)

        lab("Smoothing")
        self.smode = ttk.Combobox(f, values=["Off", "Fixed-lag", "Full (fixed-interval)"], state="readonly", width=22)
        self.smode.current(1); self.smode.pack(anchor="w")
        row = ttk.Frame(f); row.pack(anchor="w", pady=2)
        ttk.Label(row, text="lag (steps)").pack(side=tk.LEFT)
        self.lag = tk.IntVar(value=5)
        ttk.Spinbox(row, from_=1, to=40, textvariable=self.lag, width=4).pack(side=tk.LEFT, padx=4)

        lab("Show on path / belief plots")
        self.view = tk.StringVar(value="smoothed")
        ttk.Radiobutton(f, text="Filtered", variable=self.view, value="filtered", command=self.redraw).pack(anchor="w")
        ttk.Radiobutton(f, text="Smoothed", variable=self.view, value="smoothed", command=self.redraw).pack(anchor="w")

        ttk.Button(f, text="RUN", command=self.run).pack(fill=tk.X, pady=6)

    def _build_plots(self):
        right_container = ttk.Frame(self.root)
        right_container.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(right_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(right_container, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.fig = Figure(figsize=(10.5, 9.5), dpi=90)
        (self.ax_gt, self.ax_est), (self.ax_bel, self.ax_err), (self.ax_pacc, self.ax_hacc) = self.fig.subplots(
            3, 2, gridspec_kw={"height_ratios": [1, 1, 1]}
        )
        self.fig.subplots_adjust(left=0.05, right=0.97, top=0.96, bottom=0.04, hspace=0.45, wspace=0.15)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=scrollable_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        
        self.tscale = tk.Scale(scrollable_frame, from_=0, to=1, orient=tk.HORIZONTAL, label="time step t (belief panel)",
                               command=lambda v: self.redraw())
        self.tscale.pack(fill=tk.X, padx=10, pady=2)
        
        self.report = tk.Text(scrollable_frame, height=11, font=("Courier", 9), wrap="word")
        self.report.pack(fill=tk.X, padx=10, pady=5)

    # ---- actions ---------------------------------------------------------
    def rand_run(self):
        self.seed.set(int(np.random.randint(0, 99999)))
        self.run()

    def on_click(self, ev):
        if ev.inaxes is not self.ax_gt or self.case.current() != 3 or ev.xdata is None:
            return
        cell = (int(round(ev.ydata)), int(round(ev.xdata)))
        if cell in IDX:
            self.custom[self.setwhat.get()] = IDX[cell]
            order = ["sA", "gA", "sB", "gB"]
            self.setwhat.set(order[(order.index(self.setwhat.get()) + 1) % 4])
            if self.res is None or len(self.custom) < 4:
                self.redraw(preview=True)
            else:
                self.run()

    def run(self):
        seed, case = self.seed.get(), self.case.current()
        if case == 3:
            if len(self.custom) < 4:
                self.report_text("Custom case: click A start, A goal, B start, B goal on top-left grid.")
                self.redraw(preview=True)
                return
            sc = dict(self.custom)
            if not (np.isfinite(D[sc["sA"], sc["gA"]]) and np.isfinite(D[sc["sB"], sc["gB"]])):
                self.report_text("A start/goal (or B start/goal) are not connected - pick other cells.")
                return
        else:
            sc = make_scenario(case, np.random.default_rng(seed))
            
        es, em = self.eps_s.get(), self.eps_m.get()
        PA, PB, E1, E2, Wt = simulate(sc, es, em, np.random.default_rng(seed + 1000))
        Ls = make_L(E1, E2, es)
        self.res_E = (E1, E2)
        
        sm = self.smode.current()
        lag_val = None if sm == 2 else int(self.lag.get())
        Le = [(lik(a, es), lik(b, es)) for a, b in zip(E1, E2)]
        method_choice = self.method.get()

        # Run HMM if needed
        alphas_hmm = sbel_hmm = trF_hmm = trS_hmm = scoreF_hmm = scoreS_hmm = None
        if method_choice in ["hmm", "both"]:
            alphas_hmm = hmm_filter(Ls, self.T)
            sbel_hmm = alphas_hmm if sm == 0 else smooth(alphas_hmm, Ls, self.T, lag_val)
            trF_hmm = align(estimate_tracks(alphas_hmm), PA, PB)
            trS_hmm = align(estimate_tracks(sbel_hmm), PA, PB)
            scoreF_hmm = score(trF_hmm, PA, PB, Le, Wt)
            scoreS_hmm = score(trS_hmm, PA, PB, Le, Wt)

        # Run Particle Filter if needed (with isolated seed to lock noise stream)
        alphas_pf = sbel_pf = trF_pf = trS_pf = scoreF_pf = scoreS_pf = None
        if method_choice in ["pf", "both"]:
            alphas_pf = particle_filter(Ls, self.T, int(self.npart.get()), seed=seed + 2000)
            sbel_pf = alphas_pf if sm == 0 else smooth(alphas_pf, Ls, self.T, lag_val)
            trF_pf = align(estimate_tracks(alphas_pf), PA, PB)
            trS_pf = align(estimate_tracks(sbel_pf), PA, PB)
            scoreF_pf = score(trF_pf, PA, PB, Le, Wt)
            scoreS_pf = score(trS_pf, PA, PB, Le, Wt)

        # Active view selection
        if method_choice == "pf":
            alphas, sbel, trF, trS, scoreF, scoreS = alphas_pf, sbel_pf, trF_pf, trS_pf, scoreF_pf, scoreS_pf
        else:
            alphas, sbel, trF, trS, scoreF, scoreS = alphas_hmm, sbel_hmm, trF_hmm, trS_hmm, scoreF_hmm, scoreS_hmm

        self.res = dict(sc=sc, PA=PA, PB=PB, Wt=Wt, 
                        alphas=alphas, sbel=sbel, trF=trF, trS=trS,
                        scoreF=scoreF, scoreS=scoreS,
                        alphas_hmm=alphas_hmm, sbel_hmm=sbel_hmm, scoreF_hmm=scoreF_hmm, scoreS_hmm=scoreS_hmm, trS_hmm=trS_hmm,
                        alphas_pf=alphas_pf, sbel_pf=sbel_pf, scoreF_pf=scoreF_pf, scoreS_pf=scoreS_pf, trS_pf=trS_pf,
                        es=es, em=em, case=case, seed=seed, sm=sm, method_choice=method_choice)
        T_ = len(PA)
        self.tscale.configure(to=T_ - 1)
        self.tscale.set(min(self.tscale.get(), T_ - 1))
        self.make_report()
        self.redraw()

    # ---- drawing ---------------------------------------------------------
    def base(self, ax, title):
        obst = np.array([[1 if MAP[r][c] == "#" else 0 for c in range(W)] for r in range(H)])
        ax.imshow(obst, cmap=ListedColormap(["white", "#4a4a4a"]), vmin=0, vmax=1)
        ax.set_xticks(np.arange(-.5, W, 1), minor=True); ax.set_yticks(np.arange(-.5, H, 1), minor=True)
        ax.grid(which="minor", color="#bbbbbb", lw=.8)
        ax.set_xticks(range(W)); ax.set_yticks(range(H))
        ax.tick_params(labelsize=6, length=0)
        ax.set_title(title, fontsize=8.5)

    def draw_path(self, ax, path, col, off, ls, mk):
        pts = [FREE[i] for i in path]
        ax.plot([c + off for _, c in pts], [r + off for r, _ in pts], ls, color=col, lw=2, ms=4, marker=mk, alpha=.9)

    def mark(self, ax, i, col, off, sym, size):
        r, c = FREE[i]
        ax.plot(c + off, r + off, sym, color=col, ms=size, mec="black", mew=.8)

    def redraw(self, preview=False):
        for ax in (self.ax_gt, self.ax_est, self.ax_bel, self.ax_err, self.ax_pacc, self.ax_hacc):
            ax.clear()
        if preview or self.res is None:
            self.base(self.ax_gt, "Custom: click start/goal cells (A start, A goal, B start, B goal)")
            for k, col, off, sym in [("sA", COL_A, -.15, "o"), ("gA", COL_A, -.15, "*"),
                                     ("sB", COL_B, .15, "o"), ("gB", COL_B, .15, "*")]:
                if k in self.custom:
                    self.mark(self.ax_gt, self.custom[k], col, off, sym, 12)
            self.canvas.draw_idle()
            return
            
        R = self.res
        sc, PA, PB = R["sc"], R["PA"], R["PB"]
        smoothed = self.view.get() == "smoothed"
        tracks = R["trS"] if smoothed else R["trF"]
        bels = R["sbel"] if smoothed else R["alphas"]
        t = int(self.tscale.get())
        method_choice = R["method_choice"]

        # (1) Ground truth
        self.base(self.ax_gt, "Ground truth paths (hidden from the system)")
        self.draw_path(self.ax_gt, PA, COL_A, -.12, "-", ".")
        self.draw_path(self.ax_gt, PB, COL_B, .12, "-", ".")
        for k, col, off in [("A", COL_A, -.12), ("B", COL_B, .12)]:
            self.mark(self.ax_gt, sc["s" + k], col, off, "o", 11)
            self.mark(self.ax_gt, sc["g" + k], col, off, "*", 15)
            
        # (2) Calculated paths
        self.base(self.ax_est, f"Calculated paths ({method_choice.upper()} - {('smoothed' if smoothed else 'filtered')})")
        self.draw_path(self.ax_est, [a for a, _ in tracks], COL_A, -.12, "--", "s")
        self.draw_path(self.ax_est, [b for _, b in tracks], COL_B, .12, "--", "s")
        self.draw_path(self.ax_est, PA, "#999999", 0, ":", "")
        self.draw_path(self.ax_est, PB, "#999999", 0, ":", "")
        
        # (3) Belief at time t
        M = bels[t]
        occ = np.full((H, W), np.nan)
        v = M.sum(1) + M.sum(0)
        for i, (r, c) in enumerate(FREE):
            occ[r, c] = v[i]
        cm = matplotlib.colormaps["YlOrRd"].copy(); cm.set_bad("#4a4a4a")
        self.ax_bel.imshow(occ, cmap=cm, vmin=0, vmax=max(float(np.nanmax(occ)), 1e-9))
        self.ax_bel.set_xticks(np.arange(-.5, W, 1), minor=True); self.ax_bel.set_yticks(np.arange(-.5, H, 1), minor=True)
        self.ax_bel.grid(which="minor", color="#bbbbbb", lw=.8)
        self.ax_bel.set_xticks(range(W)); self.ax_bel.set_yticks(range(H)); self.ax_bel.tick_params(labelsize=6, length=0)
        for lbl, p, col in [("A", PA[t], COL_A), ("B", PB[t], COL_B)]:
            r, c = FREE[p]
            self.ax_bel.text(c + (-.2 if lbl == "A" else .2), r, lbl, color=col, ha="center", va="center",
                             fontsize=12, fontweight="bold")
        for (e, col) in [(tracks[t][0], COL_A), (tracks[t][1], COL_B)]:
            r, c = FREE[e]
            self.ax_bel.plot(c, r, "s", mfc="none", mec=col, ms=22, mew=2)
        e1d = f"e1={''.join(map(str, self._e(t)[0]))}  e2={''.join(map(str, self._e(t)[1]))}"
        self.ax_bel.set_title(f"Belief occupancy at t={t}; letters = truth, squares = estimate;  {e1d}", fontsize=7.5)
        
        ts = np.arange(len(PA))
        window = 5

        # (4) Manhattan errors vs time
        if method_choice == "both":
            score_hmm = R["scoreS_hmm" if smoothed else "scoreF_hmm"]
            score_pf = R["scoreS_pf" if smoothed else "scoreF_pf"]
            self.ax_err.plot(ts, score_hmm[0], "-", color=COL_A, label="A HMM", lw=1.5)
            self.ax_err.plot(ts, score_pf[0], ":", color=COL_A, label="A PF", lw=1.8)
            self.ax_err.plot(ts, score_hmm[1], "-", color=COL_B, label="B HMM", lw=1.5)
            self.ax_err.plot(ts, score_pf[1], ":", color=COL_B, label="B PF", lw=1.8)
        else:
            sc_ = R["scoreS" if smoothed else "scoreF"]
            nm = "smoothed" if smoothed else "filtered"
            self.ax_err.plot(ts, sc_[0], "-", color=COL_A, label=f"A {nm}", lw=1.5)
            self.ax_err.plot(ts, sc_[1], "-", color=COL_B, label=f"B {nm}", lw=1.5)
        self.ax_err.axvline(t, color="k", lw=.8, alpha=.5)
        self.ax_err.set_title("Manhattan error (cells) vs time", fontsize=8.5)
        self.ax_err.set_xlabel("t", fontsize=7.5); self.ax_err.tick_params(labelsize=6.5)
        self.ax_err.legend(fontsize=5.5, ncol=2, loc="upper right"); self.ax_err.grid(alpha=.3)

        # (5) Path Accuracy graph
        if method_choice == "both":
            s_hmm = R["scoreS_hmm" if smoothed else "scoreF_hmm"]
            s_pf = R["scoreS_pf" if smoothed else "scoreF_pf"]
            self.ax_pacc.plot(ts, np.convolve(s_hmm[2], np.ones(window)/window, mode='same'), "-", color=COL_A, label="A HMM", lw=1.5)
            self.ax_pacc.plot(ts, np.convolve(s_pf[2], np.ones(window)/window, mode='same'), ":", color=COL_A, label="A PF", lw=1.8)
        else:
            sc_ = R["scoreS" if smoothed else "scoreF"]
            nm = "smoothed" if smoothed else "filtered"
            self.ax_pacc.plot(ts, np.convolve(sc_[2], np.ones(window)/window, mode='same'), "-", color=COL_A, label=f"A {nm}", lw=1.5)
            self.ax_pacc.plot(ts, np.convolve(sc_[3], np.ones(window)/window, mode='same'), "-", color=COL_B, label=f"B {nm}", lw=1.5)
        self.ax_pacc.axvline(t, color="k", lw=.8, alpha=.5)
        self.ax_pacc.set_title("Path Accuracy (Exact Match Rate)", fontsize=8.5)
        self.ax_pacc.set_ylim(-0.05, 1.05)
        self.ax_pacc.set_xlabel("t", fontsize=7.5); self.ax_pacc.tick_params(labelsize=6.5)
        self.ax_pacc.legend(fontsize=5.5, ncol=2, loc="lower right"); self.ax_pacc.grid(alpha=.3)

        # (6) Hypothesis Accuracy graph
        if method_choice == "both":
            s_hmm = R["scoreS_hmm" if smoothed else "scoreF_hmm"]
            s_pf = R["scoreS_pf" if smoothed else "scoreF_pf"]
            self.ax_hacc.plot(ts, np.convolve(s_hmm[4], np.ones(window)/window, mode='same'), "-", color="#2ca02c", label="Ω HMM", lw=1.5)
            self.ax_hacc.plot(ts, np.convolve(s_pf[4], np.ones(window)/window, mode='same'), ":", color="#ff7f0e", label="Ω PF", lw=1.8)
        else:
            sc_ = R["scoreS" if smoothed else "scoreF"]
            nm = "smoothed" if smoothed else "filtered"
            self.ax_hacc.plot(ts, np.convolve(sc_[4], np.ones(window)/window, mode='same'), "-", color="#2ca02c", label=f"Ω {nm}", lw=1.5)
        self.ax_hacc.axvline(t, color="k", lw=.8, alpha=.5)
        self.ax_hacc.set_title("Hypothesis Accuracy (Data Association Ω)", fontsize=8.5)
        self.ax_hacc.set_ylim(-0.05, 1.05)
        self.ax_hacc.set_xlabel("t", fontsize=7.5); self.ax_hacc.tick_params(labelsize=6.5)
        self.ax_hacc.legend(fontsize=5.5, loc="lower right"); self.ax_hacc.grid(alpha=.3)

        self.canvas.draw_idle()

    def _e(self, t):
        return self.res_E[0][t], self.res_E[1][t]

    # ---- report ----------------------------------------------------------
    def report_text(self, s):
        self.report.delete("1.0", tk.END)
        self.report.insert(tk.END, s)

    def make_report(self):
        R = self.res
        sc, PA, PB = R["sc"], R["PA"], R["PB"]
        cell = lambda i: f"({FREE[i][0]},{FREE[i][1]})"
        close = int(np.sum(MAN[PA, PB] <= 1))
        
        sm = R["sm"]
        smn = ["off", "fixed-lag", "full"][sm]
        method_choice = R["method_choice"]

        if method_choice == "both":
            fA_h, fB_h, pA_h, pB_h, h_h, fh_h, fo_h = R["scoreF_hmm"]
            sA_h, sB_h, _, _, _, sh_h, so_h = R["scoreS_hmm"]
            fA_p, fB_p, pA_p, pB_p, h_p, fh_p, fo_p = R["scoreF_pf"]
            sA_p, sB_p, _, _, _, sh_p, so_p = R["scoreS_pf"]

            err_hmm = (sA_h.mean() + sB_h.mean()) / 2.0 if sm != 0 else (fA_h.mean() + fB_h.mean()) / 2.0
            err_pf = (sA_p.mean() + sB_p.mean()) / 2.0 if sm != 0 else (fA_p.mean() + fB_p.mean()) / 2.0
            
            p_hmm = (sh_h if sm != 0 else fh_h) * 100
            p_pf = (sh_p if sm != 0 else fh_p) * 100
            
            omega_hmm = (so_h if sm != 0 else fo_h) * 100
            omega_pf = (so_p if sm != 0 else fo_p) * 100

            comparison_text = (
                f"=== HMM vs PARTICLE FILTER COMPARISON ({smn.upper()}) ===\n"
                f"• Mean Manhattan Error -> Exact HMM: {err_hmm:.2f} | Particle Filter: {err_pf:.2f}\n"
                f"• Path Accuracy (Both) -> Exact HMM: {p_hmm:.1f}% | Particle Filter: {p_pf:.1f}%\n"
                f"• Hypothesis (Ω) Acc   -> Exact HMM: {omega_hmm:.1f}% | Particle Filter: {omega_pf:.1f}%\n"
            )
        else:
            fA, fB, pA_F, pB_F, h_F, fh, fo = R["scoreF"]
            sA, sB, pA_S, pB_S, h_S, sh, so = R["scoreS"]
            mean_err_F = (fA.mean() + fB.mean()) / 2.0
            mean_err_S = (sA.mean() + sB.mean()) / 2.0
            
            p_acc_val = (sh if sm != 0 else fh) * 100
            h_acc_val = (so if sm != 0 else fo) * 100

            comparison_text = (
                f"--- {method_choice.upper()} PERFORMANCE ({smn.upper()}) ---\n"
                f"• Mean Error: Filtered={mean_err_F:.2f} | Smoothed={mean_err_S:.2f}\n"
                f"• Path Accuracy (Both Exact): {p_acc_val:.1f}%\n"
                f"• Hypothesis (Ω) Accuracy: {h_acc_val:.1f}%\n"
            )

        s = (f"{CASES[R['case']]} | seed {R['seed']} | steps T={len(PA)} | eps_s={R['es']:.2f} eps_m={R['em']:.2f}\n"
             f"A: {cell(sc['sA'])} -> {cell(sc['gA'])}    B: {cell(sc['sB'])} -> {cell(sc['gB'])}\n"
             f"Steps where robots are within 1 cell: {close}/{len(PA)}\n"
             f"{comparison_text}")
        self.report_text(s)


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()