"""
HMM / Dynamic Bayesian Network Robot Localization Simulator
-----------------------------------------------------------
4 x 16 grid world, 4 noisy IR sensors [E, N, W, S], exact matrix filtering

    f_t = alpha * O_t * T * f_{t-1}

Each step: 400 samples are drawn from the posterior, Manhattan-distance
localization error is computed against the true robot position, and the
average error is plotted against the step number.

Requirements:  pip install numpy matplotlib      (Tkinter ships with Python)
Run:           python robot_localization.py
"""

import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ----------------------------------------------------------------------------
# 1. MAP  (matches the attached figure: dark cells = obstacles, 1 = wall)
# ----------------------------------------------------------------------------
GRID = np.array([
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 0
    [1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1],  # Row 1
    [1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0],  # Row 2
    [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Row 3
])
ROWS, COLS = GRID.shape
N_STATES = ROWS * COLS
FREE_MASK = (GRID.flatten() == 0)
N_FREE = int(FREE_MASK.sum())          # = 42

K_SAMPLES = 400
MAX_STEPS = N_FREE                      # 42 steps in Auto-Run
TABLE_ROWS = 20
TREND_DEGREE = 1                        # 1 = straight-line trend; try 2 or 3 for a curved fit

DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]   # E, N, W, S


# ----------------------------------------------------------------------------
# 2. MODEL FUNCTIONS
# ----------------------------------------------------------------------------
def get_neighbors(r, c):
    """Free orthogonal neighbours of (r, c)."""
    out = []
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr, nc] == 0:
            out.append((nr, nc))
    return out


def build_transition_matrix():
    """T[j, i] = P(X_t = j | X_{t-1} = i). Columns of free cells sum to 1.

    A free cell with NO free neighbour (the isolated cell at (0, 15)) cannot
    follow the "must move" rule, so it gets a self-loop to keep its column
    stochastic. The simulated robot is never started there.
    """
    T = np.zeros((N_STATES, N_STATES))
    for r in range(ROWS):
        for c in range(COLS):
            if GRID[r, c] == 1:
                continue
            i = r * COLS + c
            nbrs = get_neighbors(r, c)
            if nbrs:
                p = 1.0 / len(nbrs)
                for nr, nc in nbrs:
                    T[nr * COLS + nc, i] = p
            else:
                T[i, i] = 1.0
    return T


def get_true_sensor_bits(r, c):
    """[E, N, W, S] bits: 1 = obstacle / out of bounds, 0 = free."""
    bits = []
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < ROWS and 0 <= nc < COLS) or GRID[nr, nc] == 1:
            bits.append(1)
        else:
            bits.append(0)
    return np.array(bits)


TRUE_BITS = {(r, c): get_true_sensor_bits(r, c)
             for r in range(ROWS) for c in range(COLS)}


def build_observation_matrix(obs_bits, eps):
    """Diagonal N x N matrix O_t. Walls get likelihood 0."""
    diag = np.zeros(N_STATES)
    for r in range(ROWS):
        for c in range(COLS):
            if GRID[r, c] == 1:
                continue
            d = int(np.sum(obs_bits != TRUE_BITS[(r, c)]))
            diag[r * COLS + c] = (1 - eps) ** (4 - d) * eps ** d
    return np.diag(diag)


def generate_noisy_observation(rng, r, c, eps):
    flips = (rng.random(4) < eps).astype(int)
    return np.bitwise_xor(TRUE_BITS[(r, c)], flips)


def manhattan(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


BITS_STR = lambda b: "[" + " ".join(str(int(x)) for x in b) + "]"


# ----------------------------------------------------------------------------
# 3. SIMULATION STATE
# ----------------------------------------------------------------------------
class Localizer:
    def __init__(self):
        self.rng = np.random.default_rng()
        self.T = build_transition_matrix()
        self.reset()

    def reset(self):
        movable = [(r, c) for r in range(ROWS) for c in range(COLS)
                   if GRID[r, c] == 0 and get_neighbors(r, c)]
        self.true_pos = movable[self.rng.integers(len(movable))]
        self.f = FREE_MASK.astype(float) / N_FREE          # f_0
        self.step_no = 0
        self.errors = []          # average error per step
        self.history = []         # one dict per step (for the detailed report)
        self.last = None

    def step(self, eps):
        # 1) ground-truth random walk (no staying, no walls)
        r, c = self.true_pos
        nbrs = get_neighbors(r, c)
        if nbrs:
            self.true_pos = nbrs[self.rng.integers(len(nbrs))]
        tr, tc = self.true_pos

        # 2) noisy observation
        obs = generate_noisy_observation(self.rng, tr, tc, eps)

        # 3) exact Bayes filter:  f = alpha * O * T * f_prev
        O = build_observation_matrix(obs, eps)
        fbar = O @ self.T @ self.f
        s = fbar.sum()
        if s <= 0:                                  # numerical safety net
            fbar, s = FREE_MASK.astype(float), float(N_FREE)
        self.f = fbar / s

        # 4) Monte-Carlo samples + Manhattan error
        idx = self.rng.choice(N_STATES, size=K_SAMPLES, p=self.f)
        rows, cols = idx // COLS, idx % COLS
        errs = np.abs(rows - tr) + np.abs(cols - tc)

        self.step_no += 1
        avg = float(errs.mean())
        self.errors.append(avg)
        best = int(np.argmax(self.f))
        self.last = dict(step=self.step_no, true=(tr, tc), obs=obs,
                         true_bits=TRUE_BITS[(tr, tc)], eps=eps, avg=avg,
                         rows=rows, cols=cols, errs=errs,
                         map_cell=(best // COLS, best % COLS),
                         map_prob=float(self.f[best]))
        self.history.append(self.last)
        return self.last


# ----------------------------------------------------------------------------
# 4. GUI
# ----------------------------------------------------------------------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("HMM Robot Localization Simulator")
        root.geometry("1360x800")
        self.sim = Localizer()
        self.running = False
        self.eps_var = tk.DoubleVar(value=0.20)
        self.status = tk.StringVar()
        self._build_ui()
        self._build_plots()
        self.refresh()

    # ---------------- layout ----------------
    def _build_ui(self):
        left = ttk.Frame(self.root, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        self.right = ttk.Frame(self.root)
        self.right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ctl = ttk.LabelFrame(left, text="Control Panel", padding=8)
        ctl.pack(fill=tk.X)

        ttk.Label(ctl, text="Sensor noise  \u03b5  (0.10 \u2013 0.30)").pack(anchor="w")
        self.slider = tk.Scale(ctl, from_=0.10, to=0.30, resolution=0.01,
                               orient=tk.HORIZONTAL, variable=self.eps_var,
                               length=320)
        self.slider.pack(fill=tk.X)

        row = ttk.Frame(ctl)
        row.pack(fill=tk.X, pady=(8, 0))
        self.btn_step = ttk.Button(row, text="Step Forward", command=self.on_step)
        self.btn_step.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.btn_auto = ttk.Button(row, text="Auto-Run", command=self.toggle_auto)
        self.btn_auto.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        self.btn_reset = ttk.Button(row, text="Reset Simulation", command=self.on_reset)
        self.btn_reset.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        ttk.Label(ctl, textvariable=self.status, justify=tk.LEFT,
                  font=("Consolas", 9)).pack(anchor="w", pady=(10, 0))

        tbl = ttk.LabelFrame(left, text=f"Sample Error Table (first {TABLE_ROWS} of {K_SAMPLES})",
                             padding=6)
        tbl.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        cols = ("fit", "actual", "err")
        self.tree = ttk.Treeview(tbl, columns=cols, show="headings", height=TABLE_ROWS)
        for cid, text, w in (("fit", "Sample Fit (r, c)", 120),
                             ("actual", "Actual Location (r, c)", 140),
                             ("err", "Localization Error", 120)):
            self.tree.heading(cid, text=text)
            self.tree.column(cid, width=w, anchor="center")
        sb = ttk.Scrollbar(tbl, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.tag_configure("zero", background="#d8f5d0")

        ttk.Button(left, text="Detailed Report (all samples / all steps)",
                   command=self.open_report).pack(fill=tk.X, pady=(8, 0))

    def _build_plots(self):
        self.fig = Figure(figsize=(9, 7), dpi=100)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.38)
        self.ax_grid = self.fig.add_subplot(gs[0])
        self.ax_err = self.fig.add_subplot(gs[1])

        # --- belief heat-map ---
        self.cmap = matplotlib.colormaps["YlOrRd"].copy()
        self.cmap.set_bad("#3b3b3b")                       # walls
        data = np.ma.masked_where(GRID == 1, np.zeros((ROWS, COLS)))
        self.im = self.ax_grid.imshow(data, cmap=self.cmap, vmin=0, vmax=1,
                                      aspect="equal", interpolation="nearest")
        self.ax_grid.set_xticks(np.arange(COLS))
        self.ax_grid.set_yticks(np.arange(ROWS))
        self.ax_grid.set_xticks(np.arange(-.5, COLS, 1), minor=True)
        self.ax_grid.set_yticks(np.arange(-.5, ROWS, 1), minor=True)
        self.ax_grid.grid(which="minor", color="black", linewidth=1)
        self.ax_grid.tick_params(which="minor", length=0)
        self.cbar = self.fig.colorbar(self.im, ax=self.ax_grid, fraction=0.025, pad=0.02)
        self.cbar.set_label("belief  f(r, c)")
        self.robot_marker, = self.ax_grid.plot([], [], marker="*", color="#00e5ff",
                                               markeredgecolor="black",
                                               markersize=22, linestyle="none",
                                               label="True robot")
        self.ax_grid.legend(loc="upper right", fontsize=8, framealpha=0.9)
        self.cell_texts = []

        # --- error curve ---
        self.ax_err.set_xlabel("Step number  t")
        self.ax_err.set_ylabel("Average localization error")
        self.ax_err.set_title("Step vs. Average Localization Error (400 samples / step)")
        self.ax_err.set_xlim(0, MAX_STEPS + 1)
        self.ax_err.set_ylim(0, 8)
        self.ax_err.grid(True, alpha=0.3)
        self.err_line, = self.ax_err.plot([], [], "o-", color="#c62828", markersize=4,
                                          label="Average error (mean of 400 samples)")
        self.trend_line, = self.ax_err.plot([], [], "--", color="#1565c0", linewidth=2,
                                            label="Trend line")
        self.ax_err.legend(loc="upper right", fontsize=8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ---------------- actions ----------------
    def on_step(self):
        if self.running:
            return
        self._do_step()

    def _do_step(self):
        if self.sim.step_no >= MAX_STEPS:
            self.status.set(self._status_text() + "\n\nReached 42 steps. Press Reset.")
            return False
        self.sim.step(self.eps_var.get())
        self.refresh()
        return True

    def toggle_auto(self):
        if self.running:
            self.running = False
            self.btn_auto.config(text="Auto-Run")
            self.btn_step.state(["!disabled"])
            return
        if self.sim.step_no >= MAX_STEPS:
            self.on_reset()
        self.running = True
        self.btn_auto.config(text="Stop")
        self.btn_step.state(["disabled"])
        self._auto_tick()

    def _auto_tick(self):
        if not self.running:
            return
        if self._do_step() and self.sim.step_no < MAX_STEPS:
            self.root.after(250, self._auto_tick)
        else:
            self.running = False
            self.btn_auto.config(text="Auto-Run")
            self.btn_step.state(["!disabled"])

    def on_reset(self):
        self.running = False
        self.btn_auto.config(text="Auto-Run")
        self.btn_step.state(["!disabled"])
        self.sim.reset()
        self.refresh()

    # ---------------- drawing ----------------
    def _status_text(self):
        s = self.sim
        if s.last is None:
            return (f"Step: 0 / {MAX_STEPS}\nBelief: uniform over {N_FREE} free cells\n"
                    f"Robot position unknown to filter")
        L = s.last
        return (f"Step: {L['step']} / {MAX_STEPS}\n"
                f"True position : {L['true']}\n"
                f"True sensors  : {BITS_STR(L['true_bits'])}  [E N W S]\n"
                f"Noisy reading : {BITS_STR(L['obs'])}\n"
                f"Most likely   : {L['map_cell']}  (p = {L['map_prob']:.3f})\n"
                f"Avg error     : {L['avg']:.3f}")

    def refresh(self):
        s = self.sim
        f = s.f.reshape(ROWS, COLS)

        # heat-map
        self.im.set_data(np.ma.masked_where(GRID == 1, f))
        self.im.set_clim(0, max(float(f.max()), 1e-9))
        for t in self.cell_texts:
            t.remove()
        self.cell_texts = []
        for r in range(ROWS):
            for c in range(COLS):
                if GRID[r, c] == 0 and f[r, c] >= 0.005:
                    self.cell_texts.append(
                        self.ax_grid.text(c, r + 0.33, f"{f[r, c]:.2f}", ha="center",
                                          va="center", fontsize=6, color="black"))
        tr, tc = s.true_pos
        if s.step_no == 0:
            self.robot_marker.set_data([], [])
        else:
            self.robot_marker.set_data([tc], [tr])
        self.ax_grid.set_title(f"Belief  f(1:t)   |   step t = {s.step_no}   |   "
                               f"\u03b5 = {self.eps_var.get():.2f}")

        # error curve
        xs = list(range(1, len(s.errors) + 1))
        self.err_line.set_data(xs, s.errors)
        top = max([8] + [e + 1 for e in s.errors])
        self.ax_err.set_ylim(0, top)

        # trend line: least-squares fit, drawn only once the run is complete
        if len(s.errors) >= MAX_STEPS:
            coef = np.polyfit(xs, s.errors, TREND_DEGREE)
            self.trend_line.set_data(xs, np.polyval(coef, xs))
            if TREND_DEGREE == 1:
                label = f"Trend line (slope = {coef[0]:.3f} per step)"
            else:
                label = f"Trend line (degree {TREND_DEGREE} fit)"
        else:
            self.trend_line.set_data([], [])
            label = "Trend line (appears after step 42)"
        self.trend_line.set_label(label)
        self.ax_err.legend(loc="upper right", fontsize=8)

        self.canvas.draw_idle()
        self.status.set(self._status_text())

        # table
        self.tree.delete(*self.tree.get_children())
        if s.last is not None:
            L = s.last
            for k in range(TABLE_ROWS):
                e = int(L["errs"][k])
                self.tree.insert("", tk.END,
                                 values=(f"({L['rows'][k]}, {L['cols'][k]})",
                                         f"({L['true'][0]}, {L['true'][1]})", e),
                                 tags=("zero",) if e == 0 else ())

    # ---------------- detailed report ----------------
    def open_report(self):
        if not self.sim.history:
            messagebox.showinfo("Detailed Report", "Run at least one step first.")
            return
        win = tk.Toplevel(self.root)
        win.title("Detailed Report")
        win.geometry("760x640")
        nb = ttk.Notebook(win)
        nb.pack(fill=tk.BOTH, expand=True)

        # ---- tab 1: all samples for a chosen step ----
        t1 = ttk.Frame(nb, padding=6)
        nb.add(t1, text="Samples per step")
        top = ttk.Frame(t1)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Step:").pack(side=tk.LEFT)
        steps = [h["step"] for h in self.sim.history]
        step_var = tk.IntVar(value=steps[-1])
        spin = ttk.Combobox(top, values=steps, textvariable=step_var, width=5,
                            state="readonly")
        spin.pack(side=tk.LEFT, padx=4)
        summary = tk.StringVar()
        ttk.Label(top, textvariable=summary).pack(side=tk.LEFT, padx=10)

        frame = ttk.Frame(t1)
        frame.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        tree = ttk.Treeview(frame, columns=("n", "fit", "actual", "err"),
                            show="headings")
        for cid, text, w in (("n", "#", 50), ("fit", "Sample Fit (r, c)", 150),
                             ("actual", "Actual Location (r, c)", 170),
                             ("err", "Localization Error", 140)):
            tree.heading(cid, text=text)
            tree.column(cid, width=w, anchor="center")
        sb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        tree.tag_configure("zero", background="#d8f5d0")

        def fill(*_):
            L = self.sim.history[int(step_var.get()) - 1]
            tree.delete(*tree.get_children())
            for k in range(K_SAMPLES):
                e = int(L["errs"][k])
                tree.insert("", tk.END,
                            values=(k + 1, f"({L['rows'][k]}, {L['cols'][k]})",
                                    f"({L['true'][0]}, {L['true'][1]})", e),
                            tags=("zero",) if e == 0 else ())
            exact = float(np.mean(L["errs"] == 0)) * 100
            summary.set(f"avg = {L['avg']:.3f}   min = {int(L['errs'].min())}   "
                        f"max = {int(L['errs'].max())}   exact hits = {exact:.1f}%")
        spin.bind("<<ComboboxSelected>>", fill)
        fill()

        # ---- tab 2: per-step summary ----
        t2 = ttk.Frame(nb, padding=6)
        nb.add(t2, text="Per-step summary")
        cols = ("step", "true", "true_bits", "obs", "map", "pmap", "avg")
        tr2 = ttk.Treeview(t2, columns=cols, show="headings")
        for cid, text, w in (("step", "Step", 50), ("true", "True (r, c)", 90),
                             ("true_bits", "True bits", 90), ("obs", "Noisy bits", 90),
                             ("map", "Most likely", 90), ("pmap", "Its prob.", 80),
                             ("avg", "Avg error", 90)):
            tr2.heading(cid, text=text)
            tr2.column(cid, width=w, anchor="center")
        sb2 = ttk.Scrollbar(t2, orient=tk.VERTICAL, command=tr2.yview)
        tr2.configure(yscrollcommand=sb2.set)
        tr2.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb2.pack(side=tk.RIGHT, fill=tk.Y)
        for h in self.sim.history:
            tr2.insert("", tk.END, values=(
                h["step"], f"({h['true'][0]}, {h['true'][1]})", BITS_STR(h["true_bits"]),
                BITS_STR(h["obs"]), f"({h['map_cell'][0]}, {h['map_cell'][1]})",
                f"{h['map_prob']:.3f}", f"{h['avg']:.3f}"))

        # ---- export ----
        def export():
            path = filedialog.asksaveasfilename(defaultextension=".csv",
                                                filetypes=[("CSV", "*.csv")],
                                                parent=win)
            if not path:
                return
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["step", "epsilon", "sample_no", "sample_r", "sample_c",
                            "actual_r", "actual_c", "manhattan_error"])
                for h in self.sim.history:
                    for k in range(K_SAMPLES):
                        w.writerow([h["step"], f"{h['eps']:.2f}", k + 1,
                                    int(h["rows"][k]), int(h["cols"][k]),
                                    h["true"][0], h["true"][1], int(h["errs"][k])])
            messagebox.showinfo("Export", f"Saved to {path}", parent=win)

        ttk.Button(win, text="Export all samples to CSV", command=export).pack(
            fill=tk.X, padx=6, pady=6)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    assert N_FREE == 42, "Map should contain exactly 42 free cells"
    root = tk.Tk()
    App(root)
    root.mainloop()