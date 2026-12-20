import math
import time
from collections import deque

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox


class PointRobot3PanelSLAMGUI:
    """
    Point-robot SLAM simulator.

    Belief model per step:
        odometry prediction   x~ = x^_{t-1} + u + b          (b = injected constant drift)
        real motion           x_t = x_{t-1} + u              (or stalls with prob. 'slip')
        scan matching         x^_t = argmax_{x in x~ + W} score(scan_t, map)
    Recovery is possible iff the true pose lies in the search window x~ + W.
    """

    def __init__(self, root):
        self.root = root
        self.root.title("Point-Robot SLAM: Asymmetric Map Generator & Multi-Error Drift Inspector")

        self.rows = 15
        self.cols = 15
        self.canvas_dim = 300
        self.cell_size = self.calculate_cell_size()

        self.VAL_OBSTACLE = -1
        self.VAL_UNKNOWN = 0
        self.VAL_FREE = 1

        self.is_animating = False
        self.animation_delay = 200
        self.current_plan = []
        self.enable_correction = True
        self.step_counter = 0
        self.bump_count = 0
        self.MAX_CONSECUTIVE_BUMPS = 5

        self.last_scan_time_ms = 0.0
        self.total_scan_time_ms = 0.0
        self.scan_count = 0

        # Poses: [row, col, heading_deg]
        self.actual_pose = [1, 1, 0]
        self.drifted_pose = [1, 1, 0]
        self.intended_pose = [1, 1, 0]
        self.actual_history = []
        self.intended_history = []

        self.scores_window = None
        self.scores_tree = None

        self.last_score = 0.0
        self.rng = np.random.default_rng(42)
        self.pose_err_hist = []

        self.ground_truth = np.ones((self.rows, self.cols), dtype=int)
        self.slam_map = np.full((self.rows, self.cols), self.VAL_UNKNOWN, dtype=int)
        self.reach_mask = np.zeros((self.rows, self.cols), dtype=bool)
        self.scan_cache = {}

        self.setup_ui()
        self.apply_grid_resize()

    def calculate_cell_size(self):
        return max(8, min(self.canvas_dim // self.rows, self.canvas_dim // self.cols, 24))

    # =====================================================================
    # UI
    # =====================================================================
    @staticmethod
    def snapped(v, snap=1):
        return int(round(float(v) / snap)) * snap

    def val(self, slider, snap=1):
        return self.snapped(slider.get(), snap)

    def add_slider(self, parent, text, lo, hi, init, fmt, length=70, snap=1):
        ttk.Label(parent, text=text).pack(side=tk.LEFT, padx=2)
        lbl = ttk.Label(parent, width=8, font=("Arial", 8, "bold"))

        def on_change(v):
            lbl.config(text=fmt(self.snapped(v, snap)))

        s = ttk.Scale(parent, from_=lo, to=hi, orient=tk.HORIZONTAL, length=length, command=on_change)
        s.set(init)
        s.pack(side=tk.LEFT, padx=2)
        lbl.pack(side=tk.LEFT, padx=2)
        on_change(init)
        return s

    def setup_ui(self):
        # ---- Row 1: grid, map, controls
        f1 = ttk.Frame(self.root, padding=4)
        f1.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(f1, text="Rows:").pack(side=tk.LEFT, padx=2)
        self.rows_entry = ttk.Entry(f1, width=3)
        self.rows_entry.insert(0, str(self.rows))
        self.rows_entry.pack(side=tk.LEFT, padx=2)
        ttk.Label(f1, text="Cols:").pack(side=tk.LEFT, padx=2)
        self.cols_entry = ttk.Entry(f1, width=3)
        self.cols_entry.insert(0, str(self.cols))
        self.cols_entry.pack(side=tk.LEFT, padx=2)
        ttk.Button(f1, text="Set Grid", command=self.apply_grid_resize).pack(side=tk.LEFT, padx=3)
        ttk.Separator(f1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        self.coverage_slider = self.add_slider(f1, "Obstacles:", 5, 35, 18, lambda v: f"{v}%", length=60)
        ttk.Button(f1, text="Generate Map", command=self.generate_asymmetric_obstacles).pack(side=tk.LEFT, padx=3)
        ttk.Separator(f1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        self.corr_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f1, text="SLAM Correction", variable=self.corr_var,
                        command=lambda: setattr(self, "enable_correction", self.corr_var.get())).pack(side=tk.LEFT, padx=3)
        ttk.Button(f1, text="Step >>", command=self.single_traversal_step).pack(side=tk.LEFT, padx=2)
        ttk.Button(f1, text="Play", command=self.start_animation).pack(side=tk.LEFT, padx=2)
        ttk.Button(f1, text="Pause", command=self.pause_animation).pack(side=tk.LEFT, padx=2)
        ttk.Button(f1, text="Reset", command=self.reset_traversal).pack(side=tk.LEFT, padx=2)

        # ---- Row 2: injected errors (belief drift)
        f2 = ttk.LabelFrame(self.root, text="Odometry drift b = (Δr, Δc, Δθ): constant error in the BELIEF", padding=4)
        f2.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)
        self.offset_dr_slider = self.add_slider(f2, "Δr:", -4, 4, 1, lambda v: f"{v:+} cell")
        self.offset_dc_slider = self.add_slider(f2, "Δc:", -4, 4, 1, lambda v: f"{v:+} cell")
        self.offset_dtheta_slider = self.add_slider(f2, "Δθ:", -180, 180, 45, lambda v: f"{v:+}°", length=90, snap=15)
        ttk.Button(f2, text="Scores Window", command=self.open_scores_table_window).pack(side=tk.RIGHT, padx=5)

        # ---- Row 3: matcher + physical errors
        f3 = ttk.LabelFrame(self.root, text="Matcher window W  |  real-world errors", padding=4)
        f3.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)
        self.search_r_slider = self.add_slider(f3, "Search R:", 0, 4, 2, lambda v: f"±{v} cell")
        self.search_t_slider = self.add_slider(f3, "Search θ:", 0, 180, 90, lambda v: f"±{v}°", length=80, snap=15)
        ttk.Separator(f3, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)
        self.sensor_range_slider = self.add_slider(f3, "Range:", 1, 20, 8, lambda v: f"{v} cells")
        self.slip_slider = self.add_slider(f3, "Wheel slip:", 0, 50, 0, lambda v: f"{v}%")
        self.dropout_slider = self.add_slider(f3, "Dropout:", 0, 50, 0, lambda v: f"{v}%")

        # ---- Telemetry
        sf = ttk.LabelFrame(self.root, text="SLAM Exploration & Performance Telemetry", padding=6)
        sf.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)

        self.status_label = ttk.Label(sf, text="Status: Ready", font=("Arial", 9, "bold"), foreground="blue")
        self.status_label.pack(side=tk.LEFT, padx=5)
        self.coverage_label = ttk.Label(sf, text="Discovered: 0%", font=("Arial", 9, "bold"), foreground="#2E7D32")
        self.coverage_label.pack(side=tk.LEFT, padx=10)
        self.scan_time_label = ttk.Label(sf, text="Scan Time: 0.00 ms", font=("Arial", 9, "bold"), foreground="#7B1FA2")
        self.scan_time_label.pack(side=tk.LEFT, padx=10)
        self.err_label = ttk.Label(sf, text="Pose err: (0,0,0°) | Map err: 0.0%", font=("Arial", 9, "bold"), foreground="#00695C")
        self.err_label.pack(side=tk.LEFT, padx=10)
        self.corr_label = ttk.Label(sf, text="Shift: (0, 0, 0°) | Score: 0", font=("Arial", 9, "bold"), foreground="#D32F2F")
        self.corr_label.pack(side=tk.RIGHT, padx=5)

        rf = ttk.LabelFrame(self.root, text="Result / Accuracy Metrics", padding=4)
        rf.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)
        self.result_label = ttk.Label(rf, text="", font=("Arial", 9, "bold"), foreground="#1565C0")
        self.result_label.pack(side=tk.LEFT, padx=5)

        # ---- Panels
        df = ttk.Frame(self.root, padding=6)
        df.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        p1 = ttk.LabelFrame(df, text="1. Ground Truth Map (World)")
        p1.pack(side=tk.LEFT, padx=4, fill=tk.BOTH, expand=True)
        self.canvas_actual = tk.Canvas(p1, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_actual.pack(padx=4, pady=4)

        p2 = ttk.LabelFrame(df, text="2. Perceived Map (Ego frame)")
        p2.pack(side=tk.LEFT, padx=4, fill=tk.BOTH, expand=True)
        self.canvas_ego = tk.Canvas(p2, width=self.canvas_dim, height=self.canvas_dim, bg="#212121")
        self.canvas_ego.pack(padx=4, pady=4)

        p3 = ttk.LabelFrame(df, text="3. Complete Scanned SLAM Map (Global)")
        p3.pack(side=tk.LEFT, padx=4, fill=tk.BOTH, expand=True)
        self.canvas_global_slam = tk.Canvas(p3, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_global_slam.pack(padx=4, pady=4)

    def apply_grid_resize(self):
        try:
            r = int(self.rows_entry.get())
            c = int(self.cols_entry.get())
            if r < 8 or c < 8 or r > 35 or c > 35:
                raise ValueError
            self.rows, self.cols = r, c
        except ValueError:
            messagebox.showerror("Invalid Dimension", "Rows and Cols must be integers between 8 and 35.")
            return
        self.cell_size = self.calculate_cell_size()
        self.generate_asymmetric_obstacles()

    # =====================================================================
    # MAP GENERATION (deterministic)
    # =====================================================================
    def generate_asymmetric_obstacles(self):
        self.pause_animation()
        self.scan_cache.clear()

        gt = np.ones((self.rows, self.cols), dtype=int)
        gt[0, :] = gt[-1, :] = self.VAL_OBSTACLE
        gt[:, 0] = gt[:, -1] = self.VAL_OBSTACLE
        self.ground_truth = gt
        R, C = self.rows, self.cols

        diag_size = max(2, min(R, C) // 4)
        for i in range(diag_size):
            for c in range(C - 1 - (diag_size - i), C):
                if 0 <= i < R and 0 <= c < C:
                    gt[i, c] = self.VAL_OBSTACLE

        step_size = max(2, min(R, C) // 4)
        for i in range(step_size):
            r = R - 1 - i
            for c in range(C - 1 - (i + 1), C):
                if 0 <= r < R and 0 <= c < C:
                    gt[r, c] = self.VAL_OBSTACLE

        for r in range(R - step_size, R - 1):
            for c in range(1, max(2, step_size - 1)):
                if 0 <= r < R and 0 <= c < C:
                    gt[r, c] = self.VAL_OBSTACLE

        if R > 6 and C > 6:
            gt[0, 2] = self.VAL_OBSTACLE
            gt[2, 0] = self.VAL_OBSTACLE

        h_part = max(2, R // 3)
        gap_col = max(2, (3 * C) // 4)
        for c in range(1, C - 1):
            if c not in (gap_col, gap_col - 1):
                gt[h_part, c] = self.VAL_OBSTACLE

        v_part = max(2, (2 * C) // 5)
        gap_row = max(h_part + 2, (5 * R) // 6)
        for r in range(h_part + 1, R - 1):
            if r != gap_row:
                gt[r, v_part] = self.VAL_OBSTACLE

        for r in range(1, min(3, R - 1)):
            for c in range(1, min(3, C - 1)):
                gt[r, c] = self.VAL_FREE

        free_cells = [(r, c) for r in range(1, R - 1) for c in range(1, C - 1)
                      if gt[r, c] == self.VAL_FREE and (r, c) not in [(1, 1), (1, 2), (2, 1)]]
        n_add = int(len(free_cells) * (self.val(self.coverage_slider) / 100.0) * 0.35)
        if n_add > 0 and free_cells:
            stride = max(1, len(free_cells) // n_add)
            for idx in range(0, len(free_cells), stride):
                if n_add <= 0:
                    break
                r, c = free_cells[idx]
                gt[r, c] = self.VAL_OBSTACLE
                n_add -= 1

        # Cells reachable from the start in the REAL world (evaluation only)
        self.reach_mask = np.zeros((R, C), dtype=bool)
        q = deque([(1, 1)])
        self.reach_mask[1, 1] = True
        while q:
            r, c = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and gt[nr, nc] != self.VAL_OBSTACLE and not self.reach_mask[nr, nc]:
                    self.reach_mask[nr, nc] = True
                    q.append((nr, nc))

        self.reset_traversal()

    def reset_traversal(self):
        self.pause_animation()
        self.current_plan = []
        self.step_counter = 0
        self.bump_count = 0
        self.rng = np.random.default_rng(42)  # reproducible noise per run
        self.pose_err_hist = []
        self.slam_map = np.full((self.rows, self.cols), self.VAL_UNKNOWN, dtype=int)

        self.actual_pose = [1, 1, 0]
        self.drifted_pose = [1, 1, 0]
        self.intended_pose = [1, 1, 0]
        self.actual_history = [(1, 1, 0)]
        self.intended_history = [(1, 1, 0)]
        self.last_score = 0.0

        t0 = time.perf_counter()
        P = self.sense_local(self.actual_pose)
        self.insert_scan_into_map(P, self.actual_pose)
        self.total_scan_time_ms = (time.perf_counter() - t0) * 1000.0
        self.last_scan_time_ms = self.total_scan_time_ms
        self.scan_count = 1

        self.scan_time_label.config(text=f"Scan Time: {self.total_scan_time_ms:.2f} ms")
        self.status_label.config(text="Status: Ready", foreground="blue")
        self.corr_label.config(text="Shift: (0, 0, 0°) | Score: 0")
        self.update_error_metrics()
        self.redraw_canvases()

    # =====================================================================
    # PHYSICAL WORLD (ground truth used ONLY here + planner oracle)
    # =====================================================================
    def simulate_full_map_scan(self, pose):
        scan = np.full((self.rows, self.cols), self.VAL_UNKNOWN, dtype=int)
        r_robot, c_robot, heading_deg = pose
        max_range = float(self.sensor_range_slider.get())
        gt = self.ground_truth

        if 0 <= r_robot < self.rows and 0 <= c_robot < self.cols:
            scan[r_robot, c_robot] = self.VAL_FREE

        max_steps = int(max_range * 2)
        for ray in range(0, 360, 3):
            rad = math.radians((heading_deg + ray) % 360)
            dr, dc = math.sin(rad) * 0.5, math.cos(rad) * 0.5
            cr, cc = r_robot + 0.5, c_robot + 0.5
            for _ in range(max_steps):
                cr += dr
                cc += dc
                if math.hypot(cr - (r_robot + 0.5), cc - (c_robot + 0.5)) > max_range:
                    break
                ir, ic = int(math.floor(cr)), int(math.floor(cc))
                if ir < 0 or ir >= self.rows or ic < 0 or ic >= self.cols:
                    break
                if gt[ir, ic] == self.VAL_OBSTACLE:
                    scan[ir, ic] = self.VAL_OBSTACLE
                    break
                scan[ir, ic] = self.VAL_FREE
        return scan

    def cached_scan(self, cell):
        """Ray set is identical for every cardinal heading (ray step 3° divides 90°),
        so a scan depends only on (cell, range). Cache it."""
        key = (cell[0], cell[1], int(self.sensor_range_slider.get()))
        s = self.scan_cache.get(key)
        if s is None:
            s = self.simulate_full_map_scan((cell[0], cell[1], 0))
            self.scan_cache[key] = s
        return s

    # =====================================================================
    # SENSOR + SCAN MATCHING (robot-frame points only)
    # =====================================================================
    def sense_local(self, true_pose):
        """Return array of rows (x_fwd, y_right, value) in the robot frame."""
        scan = self.cached_scan((true_pose[0], true_pose[1]))
        idx = np.argwhere(scan != self.VAL_UNKNOWN)
        r0, c0, h = true_pose
        th = math.radians(h)
        ct, st = math.cos(th), math.sin(th)
        dr = idx[:, 0] - r0
        dc = idx[:, 1] - c0
        x = dc * ct + dr * st
        y = -dc * st + dr * ct
        v = scan[idx[:, 0], idx[:, 1]]
        P = np.column_stack([x, y, v]).astype(float)

        p = self.val(self.dropout_slider) / 100.0
        if p > 0 and len(P):
            P = P[self.rng.random(len(P)) >= p]
        return P

    def local_to_world(self, P, pose):
        r0, c0, h = pose
        th = math.radians(h)
        ct, st = math.cos(th), math.sin(th)
        wc = np.rint(c0 + P[:, 0] * ct - P[:, 1] * st).astype(int)
        wr = np.rint(r0 + P[:, 0] * st + P[:, 1] * ct).astype(int)
        return wr, wc

    def score_pose_against_map(self, P, pose):
        """Consistency score against the robot's OWN map.
        +5 obstacle agrees, +0.2 free agrees, -10 any disagreement or out-of-bounds.
        Free-on-free is weighted weakly so sliding along open space/walls is not rewarded."""
        wr, wc = self.local_to_world(P, pose)
        inb = (wr >= 0) & (wr < self.rows) & (wc >= 0) & (wc < self.cols)
        score = -10.0 * np.count_nonzero(~inb)
        v = P[inb, 2]
        m = self.slam_map[wr[inb], wc[inb]]
        known = m != self.VAL_UNKNOWN
        same = known & (v == m)
        diff = known & (v != m)
        score += 5.0 * np.count_nonzero(same & (v == self.VAL_OBSTACLE))
        score += 0.2 * np.count_nonzero(same & (v == self.VAL_FREE))
        score -= 10.0 * np.count_nonzero(diff)
        return float(score)

    def insert_scan_into_map(self, P, pose):
        wr, wc = self.local_to_world(P, pose)
        inb = (wr >= 0) & (wr < self.rows) & (wc >= 0) & (wc < self.cols)
        self.slam_map[wr[inb], wc[inb]] = P[inb, 2].astype(int)
        pct = int(np.count_nonzero(self.slam_map != self.VAL_UNKNOWN) / (self.rows * self.cols) * 100)
        self.coverage_label.config(text=f"Discovered: {pct}%")

    # =====================================================================
    # EXPLORATION PLANNER (single BFS + cached gains)
    # =====================================================================
    def compute_information_gain(self, cell):
        scan = self.cached_scan(cell)
        return int(np.count_nonzero((self.slam_map == self.VAL_UNKNOWN) & (scan != self.VAL_UNKNOWN)))

    def select_highest_info_gain_target(self):
        start = (self.intended_pose[0], self.intended_pose[1])
        parent = {start: None}
        dist = {start: 0}
        q = deque([start])
        while q:
            r, c = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                n = (r + dr, c + dc)
                if 0 <= n[0] < self.rows and 0 <= n[1] < self.cols and n not in parent \
                        and self.slam_map[n] == self.VAL_FREE:
                    parent[n] = (r, c)
                    dist[n] = dist[(r, c)] + 1
                    q.append(n)

        best, best_gain, best_d = None, 0, float("inf")
        for cell, d in dist.items():
            if not (0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols):
                continue
            g = self.compute_information_gain(cell)
            if g > 0 and (g > best_gain or (g == best_gain and d < best_d)):
                best, best_gain, best_d = cell, g, d
        if best is None:
            return []
        path, cur = [], best
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        return path[::-1]

    # =====================================================================
    # SLAM STEP: drift -> measure -> match against own map -> update map
    # =====================================================================
    def perform_template_matching_slam(self, delta_r, delta_c, motion_heading):
        t_start = time.perf_counter()

        off_r = self.val(self.offset_dr_slider)
        off_c = self.val(self.offset_dc_slider)
        off_t = self.val(self.offset_dtheta_slider, 15)

        pr = self.intended_pose[0] + delta_r + off_r
        pc = self.intended_pose[1] + delta_c + off_c
        ph = (motion_heading + off_t) % 360
        self.drifted_pose = [pr, pc, ph]

        P = self.sense_local(self.actual_pose)

        R = self.val(self.search_r_slider)
        W = self.val(self.search_t_slider, 15)

        rows_data, poses = [], []
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                for dt in range(-W, W + 1, 15):
                    h = (ph + dt) % 360
                    if h % 90 != 0:          # real robot only ever faces N/E/S/W
                        continue
                    cr, cc = pr + dr, pc + dc
                    if not (0 <= cr < self.rows and 0 <= cc < self.cols):
                        continue
                    pose = (cr, cc, h)
                    s = self.score_pose_against_map(P, pose)
                    poses.append(pose)
                    rows_data.append({"id": len(rows_data) + 1, "dr": dr, "dc": dc, "dtheta": dt,
                                      "pose": f"({cr}, {cc}, {h}°)", "score": s})

        if self.enable_correction and rows_data:
            max_s = max(d["score"] for d in rows_data)
            top = [d for d in rows_data if d["score"] == max_s]
            best = min(top, key=lambda d: (d["dr"] ** 2 + d["dc"] ** 2, abs(d["dtheta"])))
            bi = rows_data.index(best)
            self.intended_pose = list(poses[bi])
            self.last_score = best["score"]
            b_dr, b_dc, b_dt = best["dr"], best["dc"], best["dtheta"]
            self.populate_scores_table_data(rows_data, bi)
        else:
            # No correction: trust odometry (belief kept inside the map)
            self.intended_pose = [max(1, min(self.rows - 2, pr)), max(1, min(self.cols - 2, pc)), ph]
            self.last_score = self.score_pose_against_map(P, tuple(self.intended_pose))
            b_dr = b_dc = b_dt = 0

        self.insert_scan_into_map(P, self.intended_pose)

        elapsed = (time.perf_counter() - t_start) * 1000.0
        self.last_scan_time_ms = elapsed
        self.total_scan_time_ms += elapsed
        self.scan_count += 1
        self.scan_time_label.config(text=f"Scan: {elapsed:.1f} ms (total {self.total_scan_time_ms:.0f})")
        self.corr_label.config(text=f"Shift: ({b_dr}, {b_dc}, {b_dt}°) | Score: {self.last_score:.1f}")

    def compute_metrics(self):
        gt, sm = self.ground_truth, self.slam_map
        known = sm != self.VAL_UNKNOWN
        n = int(np.count_nonzero(known))
        correct = int(np.count_nonzero(sm[known] == gt[known])) if n else 0
        acc = 100.0 * correct / n if n else 0.0                      # correct / known cells

        obs_gt = gt == self.VAL_OBSTACLE
        obs_sl = sm == self.VAL_OBSTACLE
        tp = int(np.count_nonzero(obs_gt & obs_sl))
        fp = int(np.count_nonzero(~obs_gt & obs_sl))
        fn = int(np.count_nonzero(obs_gt & known & ~obs_sl))
        iou = 100.0 * tp / (tp + fp + fn) if (tp + fp + fn) else 100.0   # wall overlap

        rt = int(np.count_nonzero(self.reach_mask))
        cov = 100.0 * np.count_nonzero(known & self.reach_mask) / rt if rt else 0.0

        h = self.pose_err_hist
        rmse = math.sqrt(sum(e[0] ** 2 + e[1] ** 2 for e in h) / len(h)) if h else 0.0
        exact = 100.0 * sum(1 for e in h if e == (0, 0, 0)) / len(h) if h else 100.0
        return {"acc": acc, "iou": iou, "cov": cov, "rmse": rmse, "exact": exact, "wrong": n - correct}

    def update_error_metrics(self, record=False):
        pe = (self.intended_pose[0] - self.actual_pose[0],
              self.intended_pose[1] - self.actual_pose[1],
              (self.intended_pose[2] - self.actual_pose[2] + 180) % 360 - 180)
        if record:
            self.pose_err_hist.append(pe)
        m = self.compute_metrics()
        self.err_label.config(text=f"Pose err: ({pe[0]},{pe[1]},{pe[2]}°) | Map acc: {m['acc']:.1f}%")
        self.result_label.config(
            text=f"Map accuracy {m['acc']:.1f}% ({m['wrong']} wrong cells) | Wall IoU {m['iou']:.1f}% | "
                 f"Coverage {m['cov']:.1f}% | Pose RMSE {m['rmse']:.2f} cells | Exact-pose steps {m['exact']:.0f}%")
        return pe

    # =====================================================================
    # SCORES TABLE WINDOW
    # =====================================================================
    def open_scores_table_window(self):
        if self.scores_window is None or not tk.Toplevel.winfo_exists(self.scores_window):
            self.scores_window = tk.Toplevel(self.root)
            self.scores_window.title("SLAM Candidate Evaluation Table")
            self.scores_window.geometry("520x390")
            ttk.Label(self.scores_window, text="Candidate Evaluation (green = selected MAX)",
                      font=("Arial", 10, "bold")).pack(side=tk.TOP, pady=6)
            frame = ttk.Frame(self.scores_window)
            frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

            cols = ("cand_id", "cand_pose", "score", "status")
            self.scores_tree = ttk.Treeview(frame, columns=cols, show="headings", height=12)
            for key, text, w in (("cand_id", "Cand #", 70), ("cand_pose", "Cand Pose (r, c, θ)", 170),
                                 ("score", "Match Score", 110), ("status", "Selection", 140)):
                self.scores_tree.heading(key, text=text)
                self.scores_tree.column(key, width=w, anchor="center")
            self.scores_tree.tag_configure("max_selected", background="#C8E6C9", foreground="#1B5E20")
            self.scores_tree.tag_configure("normal", background="#FFFFFF")
            sb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.scores_tree.yview)
            self.scores_tree.configure(yscroll=sb.set)
            self.scores_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            sb.pack(side=tk.RIGHT, fill=tk.Y)
        else:
            self.scores_window.lift()

    def populate_scores_table_data(self, rows_data, best_idx):
        if not self.is_animating:
            self.open_scores_table_window()
        if self.scores_tree and tk.Toplevel.winfo_exists(self.scores_window):
            self.scores_tree.delete(*self.scores_tree.get_children())
            best_item = None
            for i, row in enumerate(rows_data):
                is_max = (i == best_idx)
                item = self.scores_tree.insert(
                    "", tk.END,
                    values=(row["id"], row["pose"], f"{row['score']:.1f}", "★ SELECTED MAX" if is_max else "Candidate"),
                    tags=("max_selected" if is_max else "normal",))
                if is_max:
                    best_item = item
            if best_item:
                self.scores_tree.see(best_item)
                self.scores_tree.selection_set(best_item)

    # =====================================================================
    # EXPLORATION CONTROL
    # =====================================================================
    def is_map_fully_explored(self):
        return not np.any(self.slam_map[self.reach_mask] == self.VAL_UNKNOWN)

    def _finish(self, text, color="green"):
        m = self.compute_metrics()
        text += f" | Accuracy {m['acc']:.1f}%, Pose RMSE {m['rmse']:.2f}"
        self.status_label.config(text=text, foreground=color)
        self.pause_animation()
        return False

    def single_traversal_step(self):
        if self.is_map_fully_explored():
            return self._finish(f"Status: Map Fully Explored! Total scan time {self.total_scan_time_ms:.1f} ms")

        self.step_counter += 1
        if self.step_counter > self.rows * self.cols * 6:
            return self._finish("Status: Stopped - step limit reached.", "red")

        if not self.current_plan:
            path = self.select_highest_info_gain_target()
            if len(path) > 1:
                self.current_plan = path[1:]
            else:
                return self._finish(f"Status: Exploration Complete. Total scan time {self.total_scan_time_ms:.1f} ms")

        next_r, next_c = self.current_plan[0]
        delta_r = next_r - self.intended_pose[0]
        delta_c = next_c - self.intended_pose[1]

        # Estimate jumped (correction / slip): plan no longer starts next to us -> replan
        if abs(delta_r) + abs(delta_c) != 1:
            self.current_plan = []
            self.status_label.config(text="Status: Estimate changed, replanning", foreground="#EF6C00")
            return True
        self.current_plan.pop(0)

        heading = self.actual_pose[2]
        if delta_c == 1:
            heading = 0
        elif delta_r == 1:
            heading = 90
        elif delta_c == -1:
            heading = 180
        elif delta_r == -1:
            heading = 270

        new_r = self.actual_pose[0] + delta_r
        new_c = self.actual_pose[1] + delta_c
        blocked = (not (0 <= new_r < self.rows and 0 <= new_c < self.cols)
                   or self.ground_truth[new_r, new_c] == self.VAL_OBSTACLE)
        slipped = False

        if blocked:
            # Bump sensor: record the wall in the robot's own map, drop the plan
            self.slam_map[next_r, next_c] = self.VAL_OBSTACLE
            self.current_plan = []
            self.bump_count += 1
            delta_r = delta_c = 0                       # encoders saw no motion
            self.actual_pose = [self.actual_pose[0], self.actual_pose[1], heading]
        else:
            self.bump_count = 0
            if self.rng.random() < self.val(self.slip_slider) / 100.0:
                slipped = True                           # wheels spin, robot stays; odometry still reports u
                self.actual_pose = [self.actual_pose[0], self.actual_pose[1], heading]
            else:
                self.actual_pose = [new_r, new_c, heading]
        self.actual_history.append(tuple(self.actual_pose))

        self.perform_template_matching_slam(delta_r, delta_c, heading)
        self.intended_history.append(tuple(self.intended_pose))
        pe = self.update_error_metrics(record=True)

        tag = "BUMP! " if blocked else ("SLIP! " if slipped else "")
        lost = pe != (0, 0, 0)
        self.status_label.config(
            text=f"Status: {tag}Exploring | Actual ({self.actual_pose[0]},{self.actual_pose[1]},{self.actual_pose[2]}°) "
                 f"| SLAM ({self.intended_pose[0]},{self.intended_pose[1]},{self.intended_pose[2]}°)",
            foreground="red" if (blocked or lost) else "blue")
        self.redraw_canvases()

        if self.bump_count >= self.MAX_CONSECUTIVE_BUMPS:
            return self._finish("Status: Localization lost (repeated bumps). Stopped.", "red")
        if self.is_map_fully_explored():
            return self._finish(f"Status: Map Fully Explored! Total scan time {self.total_scan_time_ms:.1f} ms")
        return True

    def start_animation(self):
        if not self.is_animating:
            self.is_animating = True
            self.animation_loop()

    def pause_animation(self):
        self.is_animating = False

    def animation_loop(self):
        if self.is_animating:
            if self.single_traversal_step():
                self.root.after(self.animation_delay, self.animation_loop)

    # =====================================================================
    # DRAWING
    # =====================================================================
    def world_to_ego_screen(self, r, c, robot_r, robot_c, heading_deg, cx, cy):
        alpha = -math.radians(heading_deg) - math.pi / 2.0
        dc, dr = c - robot_c, r - robot_r
        rot_dc = dc * math.cos(alpha) - dr * math.sin(alpha)
        rot_dr = dc * math.sin(alpha) + dr * math.cos(alpha)
        return cx + rot_dc * self.cell_size, cy + rot_dr * self.cell_size

    def draw_point_robot(self, canvas, cx, cy, heading_deg=270, color="#4CAF50", is_ego=False, label=None):
        rad_pt = 4
        canvas.create_oval(cx - rad_pt, cy - rad_pt, cx + rad_pt, cy + rad_pt, fill=color, outline="white", width=1.5)
        L = self.cell_size * 0.75
        if is_ego:
            ex, ey = cx, cy - L
        else:
            rad = math.radians(heading_deg)
            ex, ey = cx + L * math.cos(rad), cy + L * math.sin(rad)
        canvas.create_line(cx, cy, ex, ey, fill=color, width=2, arrow=tk.LAST, arrowshape=(5, 7, 3))
        if label:
            canvas.create_text(cx, cy - 11, text=label, fill=color, font=("Arial", 8, "bold"))

    def redraw_canvases(self):
        cs = self.cell_size
        cx0, cy0 = self.canvas_dim / 2.0, self.canvas_dim / 2.0

        # PANEL 1: ground truth
        self.canvas_actual.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                fill = "#212121" if self.ground_truth[r, c] == self.VAL_OBSTACLE else "#FFFFFF"
                self.canvas_actual.create_rectangle(c * cs, r * cs, (c + 1) * cs, (r + 1) * cs,
                                                    fill=fill, outline="#E0E0E0")
        for i in range(len(self.actual_history) - 1):
            r1, c1, _ = self.actual_history[i]
            r2, c2, _ = self.actual_history[i + 1]
            self.canvas_actual.create_line((c1 + .5) * cs, (r1 + .5) * cs, (c2 + .5) * cs, (r2 + .5) * cs,
                                           fill="#4CAF50", width=2)

        dr_r, dr_c, dr_h = self.drifted_pose
        drift_cx, drift_cy = (dr_c + .5) * cs, (dr_r + .5) * cs
        self.draw_point_robot(self.canvas_actual, drift_cx, drift_cy, dr_h, "#E91E63", label="Drift")

        cr_r, cr_c, cr_h = self.intended_pose
        corr_cx, corr_cy = (cr_c + .5) * cs, (cr_r + .5) * cs
        if (drift_cx, drift_cy) != (corr_cx, corr_cy):
            self.canvas_actual.create_line(drift_cx, drift_cy, corr_cx, corr_cy,
                                           fill="#00BCD4", width=2, arrow=tk.LAST, arrowshape=(6, 8, 3))
        ar, ac, ah = self.actual_pose
        self.draw_point_robot(self.canvas_actual, (ac + .5) * cs, (ar + .5) * cs, ah, "#4CAF50", label="Actual")

        # PANEL 2: perceived (ego frame of the ESTIMATED pose)
        self.canvas_ego.delete("all")
        er, ec, eh = self.intended_pose
        rr, rc = er + 0.5, ec + 0.5
        for r in range(self.rows):
            for c in range(self.cols):
                pts = []
                for (rr_, cc_) in ((r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)):
                    pts.extend(self.world_to_ego_screen(rr_, cc_, rr, rc, eh, cx0, cy0))
                s = self.slam_map[r, c]
                fill = "#D32F2F" if s == self.VAL_OBSTACLE else ("#E8F5E9" if s == self.VAL_FREE else "#121212")
                self.canvas_ego.create_polygon(pts, fill=fill, outline="#424242")

        for i in range(len(self.intended_history) - 1):
            r1, c1, _ = self.intended_history[i]
            r2, c2, _ = self.intended_history[i + 1]
            x1, y1 = self.world_to_ego_screen(r1 + .5, c1 + .5, rr, rc, eh, cx0, cy0)
            x2, y2 = self.world_to_ego_screen(r2 + .5, c2 + .5, rr, rc, eh, cx0, cy0)
            self.canvas_ego.create_line(x1, y1, x2, y2, fill="#FF9800", width=2)

        dsx, dsy = self.world_to_ego_screen(dr_r + .5, dr_c + .5, rr, rc, eh, cx0, cy0)
        if (dsx, dsy) != (cx0, cy0):
            rel_h = (dr_h - eh + 270) % 360
            self.draw_point_robot(self.canvas_ego, dsx, dsy, rel_h, "#E91E63", label="Drift")
            self.canvas_ego.create_line(dsx, dsy, cx0, cy0, fill="#00BCD4", width=2, arrow=tk.LAST)
        self.draw_point_robot(self.canvas_ego, cx0, cy0, 270, "#FF5722", is_ego=True, label="Corrected")

        # PANEL 3: global SLAM map
        self.canvas_global_slam.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                s = self.slam_map[r, c]
                fill = "#D32F2F" if s == self.VAL_OBSTACLE else ("#E8F5E9" if s == self.VAL_FREE else "#424242")
                self.canvas_global_slam.create_rectangle(c * cs, r * cs, (c + 1) * cs, (r + 1) * cs,
                                                         fill=fill, outline="#BDBDBD")
        for i in range(len(self.intended_history) - 1):
            r1, c1, _ = self.intended_history[i]
            r2, c2, _ = self.intended_history[i + 1]
            self.canvas_global_slam.create_line((c1 + .5) * cs, (r1 + .5) * cs, (c2 + .5) * cs, (r2 + .5) * cs,
                                                fill="#FF9800", width=2)
        self.draw_point_robot(self.canvas_global_slam, corr_cx, corr_cy, cr_h, "#FF5722", label="SLAM")


if __name__ == "__main__":
    root = tk.Tk()
    app = PointRobot3PanelSLAMGUI(root)
    root.mainloop()
