import math
import time
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

class PointRobot5PanelSLAMGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Probabilistic SLAM: Physical Collision Guard & 5-Panel Evaluation Suite")

        # Grid & Canvas Configuration
        self.rows = 15
        self.cols = 15
        self.canvas_dim = 230
        self.cell_size = self.calculate_cell_size()

        # Ground Truth Matrix Values
        self.VAL_OBSTACLE = -1
        self.VAL_FREE = 1

        # Log-Odds Parameters
        self.L_PRIOR = 0.0          # P = 0.5 (Unknown)
        self.L_OCC = 0.85           # Evidence for obstacle
        self.L_FREE = -0.40         # Evidence for free space
        self.L_MIN = -5.0           # Clamp ~0.006 probability
        self.L_MAX = 5.0            # Clamp ~0.993 probability

        # Probability Thresholds for Reconstruction & Traversal
        self.P_OCC_THRESH = 0.65
        self.P_FREE_THRESH = 0.35

        # Execution Controls
        self.is_animating = False
        self.animation_delay = 180  # ms
        self.current_plan = []
        self.enable_correction = True

        # Telemetry & Performance
        self.last_scan_time_ms = 0.0
        self.total_scan_time_ms = 0.0
        self.scan_count = 0

        # Poses: [row, col, heading_deg]
        self.actual_pose = [1, 1, 0]
        self.drifted_pose = [1, 1, 0]
        self.intended_pose = [1, 1, 0]

        # Traversal History
        self.actual_history = []
        self.intended_history = []

        # Table Window Handle
        self.scores_window = None
        self.scores_tree = None

        # Maps
        self.ground_truth = np.ones((self.rows, self.cols), dtype=int)
        self.log_odds_map = np.full((self.rows, self.cols), self.L_PRIOR, dtype=float)

        self.setup_ui()
        self.apply_grid_resize()

    def calculate_cell_size(self):
        return max(8, min(self.canvas_dim // self.rows, self.canvas_dim // self.cols, 20))

    def setup_ui(self):
        # -------------------------------------------------------------
        # TOP TOOLBAR 1: GRID, SENSOR & EXECUTION CONTROLS
        # -------------------------------------------------------------
        top_frame1 = ttk.Frame(self.root, padding=4)
        top_frame1.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top_frame1, text="Rows:").pack(side=tk.LEFT, padx=2)
        self.rows_entry = ttk.Entry(top_frame1, width=3)
        self.rows_entry.insert(0, str(self.rows))
        self.rows_entry.pack(side=tk.LEFT, padx=2)

        ttk.Label(top_frame1, text="Cols:").pack(side=tk.LEFT, padx=2)
        self.cols_entry = ttk.Entry(top_frame1, width=3)
        self.cols_entry.insert(0, str(self.cols))
        self.cols_entry.pack(side=tk.LEFT, padx=2)

        ttk.Button(top_frame1, text="Set Grid", command=self.apply_grid_resize).pack(side=tk.LEFT, padx=3)
        ttk.Separator(top_frame1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        ttk.Label(top_frame1, text="Obstacles:").pack(side=tk.LEFT, padx=2)
        self.coverage_slider = ttk.Scale(
            top_frame1, from_=5, to=35, orient=tk.HORIZONTAL, length=50,
            command=lambda v: self.obs_val_label.config(text=f"{int(float(v))}%")
        )
        self.coverage_slider.set(18)
        self.coverage_slider.pack(side=tk.LEFT, padx=2)
        self.obs_val_label = ttk.Label(top_frame1, text="18%", width=4, font=("Arial", 8, "bold"))
        self.obs_val_label.pack(side=tk.LEFT, padx=2)

        ttk.Button(top_frame1, text="Generate Map", command=self.generate_asymmetric_obstacles).pack(side=tk.LEFT, padx=3)
        ttk.Separator(top_frame1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        ttk.Label(top_frame1, text="Sensor Range:").pack(side=tk.LEFT, padx=2)
        self.sensor_range_slider = ttk.Scale(
            top_frame1, from_=1, to=20, orient=tk.HORIZONTAL, length=45,
            command=lambda v: self.sensor_val_label.config(text=f"{int(float(v))} cells")
        )
        self.sensor_range_slider.set(8)
        self.sensor_range_slider.pack(side=tk.LEFT, padx=2)
        self.sensor_val_label = ttk.Label(top_frame1, text="8 cells", width=6, font=("Arial", 8, "bold"))
        self.sensor_val_label.pack(side=tk.LEFT, padx=2)

        ttk.Label(top_frame1, text="Noise σ:").pack(side=tk.LEFT, padx=2)
        self.sensor_noise_slider = ttk.Scale(
            top_frame1, from_=0.0, to=0.8, orient=tk.HORIZONTAL, length=45,
            command=lambda v: self.noise_val_label.config(text=f"{float(v):.2f}")
        )
        self.sensor_noise_slider.set(0.25)
        self.sensor_noise_slider.pack(side=tk.LEFT, padx=2)
        self.noise_val_label = ttk.Label(top_frame1, text="0.25", width=4, font=("Arial", 8, "bold"))
        self.noise_val_label.pack(side=tk.LEFT, padx=2)

        ttk.Separator(top_frame1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        self.corr_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top_frame1, text="SLAM Corr.", variable=self.corr_var, command=self.toggle_correction).pack(side=tk.LEFT, padx=3)

        ttk.Button(top_frame1, text="Step >>", command=self.single_traversal_step).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_frame1, text="Play", command=self.start_animation).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_frame1, text="Pause", command=self.pause_animation).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_frame1, text="Reset", command=self.reset_traversal).pack(side=tk.LEFT, padx=2)

        # -------------------------------------------------------------
        # TOP TOOLBAR 2: SYSTEMATIC ODOMETRY DRIFT
        # -------------------------------------------------------------
        top_frame2 = ttk.LabelFrame(self.root, text="Odometry Systematic Drift Controls", padding=3)
        top_frame2.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)

        fr_dr = ttk.Frame(top_frame2)
        fr_dr.pack(side=tk.LEFT, padx=5)
        ttk.Label(fr_dr, text="Δr Drift:").pack(side=tk.LEFT)
        self.offset_dr_slider = ttk.Scale(fr_dr, from_=-2, to=2, orient=tk.HORIZONTAL, length=60,
                                          command=lambda v: self.offset_dr_lbl.config(text=f"{int(round(float(v))):+} cell"))
        self.offset_dr_slider.set(1)
        self.offset_dr_slider.pack(side=tk.LEFT)
        self.offset_dr_lbl = ttk.Label(fr_dr, text="+1 cell", width=6, font=("Arial", 8, "bold"))
        self.offset_dr_lbl.pack(side=tk.LEFT)

        fr_dc = ttk.Frame(top_frame2)
        fr_dc.pack(side=tk.LEFT, padx=5)
        ttk.Label(fr_dc, text="Δc Drift:").pack(side=tk.LEFT)
        self.offset_dc_slider = ttk.Scale(fr_dc, from_=-2, to=2, orient=tk.HORIZONTAL, length=60,
                                          command=lambda v: self.offset_dc_lbl.config(text=f"{int(round(float(v))):+} cell"))
        self.offset_dc_slider.set(1)
        self.offset_dc_slider.pack(side=tk.LEFT)
        self.offset_dc_lbl = ttk.Label(fr_dc, text="+1 cell", width=6, font=("Arial", 8, "bold"))
        self.offset_dc_lbl.pack(side=tk.LEFT)

        fr_dt = ttk.Frame(top_frame2)
        fr_dt.pack(side=tk.LEFT, padx=5)
        ttk.Label(fr_dt, text="Δθ Drift:").pack(side=tk.LEFT)
        self.offset_dtheta_slider = ttk.Scale(fr_dt, from_=-90, to=90, orient=tk.HORIZONTAL, length=70,
                                              command=lambda v: self.offset_dtheta_lbl.config(text=f"{int(round(float(v)/15.0))*15:+}°"))
        self.offset_dtheta_slider.set(45)
        self.offset_dtheta_slider.pack(side=tk.LEFT)
        self.offset_dtheta_lbl = ttk.Label(fr_dt, text="+45°", width=5, font=("Arial", 8, "bold"))
        self.offset_dtheta_lbl.pack(side=tk.LEFT)

        ttk.Button(top_frame2, text="Evaluation Table", command=self.open_scores_table_window).pack(side=tk.RIGHT, padx=5)

        # -------------------------------------------------------------
        # TELEMETRY DISPLAY
        # -------------------------------------------------------------
        status_frame = ttk.LabelFrame(self.root, text="SLAM Telemetry & Physical Collision Status", padding=4)
        status_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)

        self.status_label = ttk.Label(status_frame, text="Status: Ready | Probabilistic Framework Active", font=("Arial", 9, "bold"), foreground="blue")
        self.status_label.pack(side=tk.LEFT, padx=5)

        self.accuracy_label = ttk.Label(status_frame, text="Map Fidelity: 0%", font=("Arial", 9, "bold"), foreground="#2E7D32")
        self.accuracy_label.pack(side=tk.LEFT, padx=15)

        self.scan_time_label = ttk.Label(status_frame, text="Total Time: 0.00 ms", font=("Arial", 9, "bold"), foreground="#7B1FA2")
        self.scan_time_label.pack(side=tk.LEFT, padx=15)

        self.corr_label = ttk.Label(status_frame, text="Correction: (0, 0, 0°)", font=("Arial", 9, "bold"), foreground="#D32F2F")
        self.corr_label.pack(side=tk.RIGHT, padx=5)

        # -------------------------------------------------------------
        # 5-PANEL DISPLAY LAYOUT
        # -------------------------------------------------------------
        display_frame = ttk.Frame(self.root, padding=4)
        display_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        row1_frame = ttk.Frame(display_frame)
        row1_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=2)

        p1 = ttk.LabelFrame(row1_frame, text="1. Physical World + Live LiDAR Beams")
        p1.pack(side=tk.LEFT, padx=3, fill=tk.BOTH, expand=True)
        self.canvas_actual = tk.Canvas(p1, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_actual.pack(padx=2, pady=2)

        p2 = ttk.LabelFrame(row1_frame, text="2. Occupancy Probability P(Occupied)")
        p2.pack(side=tk.LEFT, padx=3, fill=tk.BOTH, expand=True)
        self.canvas_prob = tk.Canvas(p2, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_prob.pack(padx=2, pady=2)

        p3 = ttk.LabelFrame(row1_frame, text="3. Shannon Entropy / Uncertainty H(P)")
        p3.pack(side=tk.LEFT, padx=3, fill=tk.BOTH, expand=True)
        self.canvas_entropy = tk.Canvas(p3, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_entropy.pack(padx=2, pady=2)

        row2_frame = ttk.Frame(display_frame)
        row2_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=2)

        p4 = ttk.LabelFrame(row2_frame, text="4. Final Reconstructed SLAM Map")
        p4.pack(side=tk.LEFT, padx=3, fill=tk.BOTH, expand=True)
        self.canvas_slam = tk.Canvas(p4, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_slam.pack(padx=2, pady=2)

        p5 = ttk.LabelFrame(row2_frame, text="5. Ground Truth vs. SLAM Comparison (Error Map)")
        p5.pack(side=tk.LEFT, padx=3, fill=tk.BOTH, expand=True)
        self.canvas_diff = tk.Canvas(p5, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_diff.pack(padx=2, pady=2)

    def toggle_correction(self):
        self.enable_correction = self.corr_var.get()

    def apply_grid_resize(self):
        try:
            r = int(self.rows_entry.get())
            c = int(self.cols_entry.get())
            if r < 8 or c < 8 or r > 35 or c > 35:
                raise ValueError
            self.rows = r
            self.cols = c
        except ValueError:
            messagebox.showerror("Invalid Dimension", "Rows and Cols must be integers between 8 and 35.")
            return

        self.cell_size = self.calculate_cell_size()
        self.generate_asymmetric_obstacles()

    def generate_asymmetric_obstacles(self):
        self.pause_animation()
        self.ground_truth = np.ones((self.rows, self.cols), dtype=int)
        self.ground_truth[0, :] = self.VAL_OBSTACLE
        self.ground_truth[-1, :] = self.VAL_OBSTACLE
        self.ground_truth[:, 0] = self.VAL_OBSTACLE
        self.ground_truth[:, -1] = self.VAL_OBSTACLE

        diag_size = max(2, min(self.rows, self.cols) // 4)
        for i in range(diag_size):
            r = i
            c_start = self.cols - 1 - (diag_size - i)
            for c in range(c_start, self.cols):
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    self.ground_truth[r, c] = self.VAL_OBSTACLE

        step_size = max(2, min(self.rows, self.cols) // 4)
        for i in range(step_size):
            r = self.rows - 1 - i
            c_start = self.cols - 1 - (i + 1)
            for c in range(c_start, self.cols):
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    self.ground_truth[r, c] = self.VAL_OBSTACLE

        h_partition = max(2, self.rows // 3)
        gap_col = max(2, (3 * self.cols) // 4)
        for c in range(1, self.cols - 1):
            if c != gap_col and c != (gap_col - 1) and self.ground_truth[h_partition, c] != self.VAL_OBSTACLE:
                self.ground_truth[h_partition, c] = self.VAL_OBSTACLE

        for r_s in range(1, min(3, self.rows - 1)):
            for c_s in range(1, min(3, self.cols - 1)):
                self.ground_truth[r_s, c_s] = self.VAL_FREE

        free_cells = [
            (r, c) for r in range(1, self.rows - 1) for c in range(1, self.cols - 1)
            if self.ground_truth[r, c] == self.VAL_FREE and (r, c) not in [(1, 1), (1, 2), (2, 1)]
        ]

        coverage_pct = self.coverage_slider.get()
        num_additional = int(len(free_cells) * (coverage_pct / 100.0) * 0.35)
        if num_additional > 0 and free_cells:
            step = max(1, len(free_cells) // num_additional)
            for idx in range(0, len(free_cells), step):
                if num_additional <= 0:
                    break
                r, c = free_cells[idx]
                self.ground_truth[r, c] = self.VAL_OBSTACLE
                num_additional -= 1

        self.reset_traversal()

    def reset_traversal(self):
        self.pause_animation()
        self.current_plan = []
        self.log_odds_map = np.full((self.rows, self.cols), self.L_PRIOR, dtype=float)

        self.last_scan_time_ms = 0.0
        self.total_scan_time_ms = 0.0
        self.scan_count = 0

        sr, sc = 1, 1
        self.actual_pose = [sr, sc, 0]
        self.drifted_pose = [sr, sc, 0]
        self.intended_pose = [sr, sc, 0]
        self.actual_history = [(sr, sc, 0)]
        self.intended_history = [(sr, sc, 0)]

        t0 = time.perf_counter()
        raw_sensor_data = self.read_physical_lidar_sensor()
        self.update_log_odds_map(raw_sensor_data, self.intended_pose)
        t1 = time.perf_counter()

        self.total_scan_time_ms = (t1 - t0) * 1000.0
        self.scan_count = 1

        self.scan_time_label.config(text=f"Total Time: {self.total_scan_time_ms:.2f} ms")
        self.status_label.config(text="Status: Ready | Framework Active.", foreground="blue")
        self.corr_label.config(text="Correction: (0, 0, 0°)")
        self.redraw_canvases()

    def read_physical_lidar_sensor(self):
        r_robot, c_robot, heading_deg = self.actual_pose
        max_range_cells = float(self.sensor_range_slider.get())
        noise_std = float(self.sensor_noise_slider.get())

        raw_rays = []
        for ray_angle in range(0, 360, 5):
            angle_deg = (heading_deg + ray_angle) % 360
            rad = math.radians(angle_deg)
            dr = math.sin(rad)
            dc = math.cos(rad)

            curr_r = float(r_robot) + 0.5
            curr_c = float(c_robot) + 0.5
            true_dist = max_range_cells
            hit_cell = None

            max_steps = int(max_range_cells * 4)
            for _ in range(max_steps):
                curr_r += dr * 0.25
                curr_c += dc * 0.25
                dist = math.hypot(curr_r - (r_robot + 0.5), curr_c - (c_robot + 0.5))

                if dist > max_range_cells:
                    break

                cell_r = int(math.floor(curr_r))
                cell_c = int(math.floor(curr_c))

                if cell_r < 0 or cell_r >= self.rows or cell_c < 0 or cell_c >= self.cols:
                    break

                if self.ground_truth[cell_r, cell_c] == self.VAL_OBSTACLE:
                    true_dist = dist
                    hit_cell = (cell_r, cell_c)
                    break

            noisy_dist = max(0.1, true_dist + np.random.normal(0, noise_std))
            if noisy_dist > max_range_cells:
                noisy_dist = max_range_cells
                hit_cell = None

            raw_rays.append((angle_deg, noisy_dist, hit_cell))

        return raw_rays

    def log_odds_to_probability(self, l_val):
        return 1.0 / (1.0 + np.exp(-l_val))

    def compute_entropy(self, p):
        if p <= 0.01 or p >= 0.99:
            return 0.0
        return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

    def update_log_odds_map(self, raw_sensor_rays, pose):
        r_robot, c_robot, _ = pose
        max_range = float(self.sensor_range_slider.get())

        for angle_deg, dist, _ in raw_sensor_rays:
            rad = math.radians(angle_deg)
            dr = math.sin(rad)
            dc = math.cos(rad)

            step_size = 0.4
            num_steps = int(dist / step_size)

            for i in range(num_steps):
                curr_r = int(math.floor(r_robot + 0.5 + dr * i * step_size))
                curr_c = int(math.floor(c_robot + 0.5 + dc * i * step_size))

                if 0 <= curr_r < self.rows and 0 <= curr_c < self.cols:
                    self.log_odds_map[curr_r, curr_c] = np.clip(
                        self.log_odds_map[curr_r, curr_c] + self.L_FREE,
                        self.L_MIN, self.L_MAX
                    )

            if dist < max_range:
                hit_r = int(math.floor(r_robot + 0.5 + dr * dist))
                hit_c = int(math.floor(c_robot + 0.5 + dc * dist))
                if 0 <= hit_r < self.rows and 0 <= hit_c < self.cols:
                    self.log_odds_map[hit_r, hit_c] = np.clip(
                        self.log_odds_map[hit_r, hit_c] + self.L_OCC,
                        self.L_MIN, self.L_MAX
                    )

    def generate_expected_scan_from_belief(self, candidate_pose):
        cand_r, cand_c, cand_h = candidate_pose
        max_range = float(self.sensor_range_slider.get())
        expected_scan = []

        for ray_angle in range(0, 360, 5):
            angle_deg = (cand_h + ray_angle) % 360
            rad = math.radians(angle_deg)
            dr = math.sin(rad)
            dc = math.cos(rad)

            exp_dist = max_range
            for step in range(1, int(max_range * 2) + 1):
                cr = int(math.floor(cand_r + 0.5 + dr * step * 0.5))
                cc = int(math.floor(cand_c + 0.5 + dc * step * 0.5))

                if not (0 <= cr < self.rows and 0 <= cc < self.cols):
                    break

                if self.log_odds_to_probability(self.log_odds_map[cr, cc]) > 0.65:
                    exp_dist = step * 0.5
                    break

            expected_scan.append(exp_dist)

        return expected_scan

    def compute_scan_match_score(self, raw_sensor_rays, candidate_pose):
        expected_dists = self.generate_expected_scan_from_belief(candidate_pose)
        actual_dists = [ray[1] for ray in raw_sensor_rays]
        diffs = np.array(actual_dists) - np.array(expected_dists)
        return int(-np.sum(diffs ** 2))

    def perform_template_matching_slam(self, delta_r, delta_c, intended_heading):
        t_start = time.perf_counter()

        offset_r = int(round(self.offset_dr_slider.get()))
        offset_c = int(round(self.offset_dc_slider.get()))
        offset_theta = int(round(self.offset_dtheta_slider.get() / 15.0)) * 15

        raw_drift_r = max(1, min(self.rows - 2, self.intended_pose[0] + delta_r + offset_r))
        raw_drift_c = max(1, min(self.cols - 2, self.intended_pose[1] + delta_c + offset_c))
        drifted_heading = (intended_heading + offset_theta) % 360
        self.drifted_pose = [raw_drift_r, raw_drift_c, drifted_heading]

        raw_sensor_rays = self.read_physical_lidar_sensor()

        search_range_r = max(2, abs(offset_r))
        search_range_c = max(2, abs(offset_c))
        dtheta_steps = [0, -90, -45, -30, -15, 15, 30, 45, 90]

        candidate_rows = []
        cand_idx = 1

        for dr in range(-search_range_r, search_range_r + 1):
            for dc in range(-search_range_c, search_range_c + 1):
                for dtheta in dtheta_steps:
                    cand_r = self.drifted_pose[0] + dr
                    cand_c = self.drifted_pose[1] + dc
                    cand_h = (self.drifted_pose[2] + dtheta) % 360

                    if 0 <= cand_r < self.rows and 0 <= cand_c < self.cols:
                        score = self.compute_scan_match_score(raw_sensor_rays, (cand_r, cand_c, cand_h))
                        candidate_rows.append({
                            "id": cand_idx,
                            "pose": (cand_r, cand_c, cand_h),
                            "dr": dr, "dc": dc, "dtheta": dtheta,
                            "score": score
                        })
                        cand_idx += 1

        if self.enable_correction and candidate_rows:
            max_score = max(c["score"] for c in candidate_rows)
            top_cands = [c for c in candidate_rows if c["score"] == max_score]
            best_cand = min(top_cands, key=lambda c: (c["dr"]**2 + c["dc"]**2, abs(c["dtheta"])))

            self.intended_pose = list(best_cand["pose"])
            best_dr, best_dc, best_dtheta = best_cand["dr"], best_cand["dc"], best_cand["dtheta"]
            self.populate_scores_table_data(candidate_rows, candidate_rows.index(best_cand))
        else:
            self.intended_pose = list(self.drifted_pose)
            best_dr, best_dc, best_dtheta = 0, 0, 0

        self.update_log_odds_map(raw_sensor_rays, self.intended_pose)

        t_end = time.perf_counter()
        elapsed_ms = (t_end - t_start) * 1000.0

        self.last_scan_time_ms = elapsed_ms
        self.total_scan_time_ms += elapsed_ms
        self.scan_count += 1

        self.scan_time_label.config(text=f"Total Time: {self.total_scan_time_ms:.2f} ms | Step: {elapsed_ms:.2f} ms")
        self.corr_label.config(text=f"Correction: ({best_dr}, {best_dc}, {best_dtheta}°)")

    # =========================================================================
    # UNFREEZING FRONTIER EXPLORATION & ROBUST PATH PLANNING
    # =========================================================================
    def select_highest_info_gain_target(self):
        """Allows traversal through Free and Unknown space (P < 0.65) to reach frontiers."""
        curr_r, curr_c, _ = self.intended_pose
        queue = [(curr_r, curr_c)]
        visited = {(curr_r, curr_c)}
        reachable = []

        # 1. Flood-fill to find all non-obstacle reachable cells (P < P_OCC_THRESH)
        while queue:
            r, c = queue.pop(0)
            reachable.append((r, c))
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    p_val = self.log_odds_to_probability(self.log_odds_map[nr, nc])
                    if p_val < self.P_OCC_THRESH and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append((nr, nc))

        # 2. Score candidate frontier targets by information gain (Shannon Entropy)
        candidate_targets = []
        for cand_r, cand_c in reachable:
            gain = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = cand_r + dr, cand_c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        p = self.log_odds_to_probability(self.log_odds_map[nr, nc])
                        gain += self.compute_entropy(p)

            if gain > 0.1:
                candidate_targets.append((gain, cand_r, cand_c))

        # Sort targets by highest information gain first
        candidate_targets.sort(key=lambda item: item[0], reverse=True)

        # 3. Iterate candidates in descending order until a valid BFS path is found
        for gain, cand_r, cand_c in candidate_targets:
            path = self.find_bfs_path((curr_r, curr_c), (cand_r, cand_c))
            if path and len(path) > 1:
                return path

        return []

    def find_bfs_path(self, start, goal):
        """BFS path planner traversing non-obstacle cells (P < P_OCC_THRESH)."""
        if start == goal:
            return [start]

        queue = [[start]]
        visited = {start}

        while queue:
            path = queue.pop(0)
            curr = path[-1]
            if curr == goal:
                return path

            r, c = curr
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    p_val = self.log_odds_to_probability(self.log_odds_map[nr, nc])
                    # Allow traversing non-obstacle space or reaching exact goal
                    if (p_val < self.P_OCC_THRESH or (nr, nc) == goal) and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append(path + [(nr, nc)])
        return []

    def compute_map_fidelity(self):
        probs = self.log_odds_to_probability(self.log_odds_map)
        correct_cells = 0
        total_cells = self.rows * self.cols

        for r in range(self.rows):
            for c in range(self.cols):
                gt_val = self.ground_truth[r, c]
                p = probs[r, c]

                if p > self.P_OCC_THRESH and gt_val == self.VAL_OBSTACLE:
                    correct_cells += 1
                elif p < self.P_FREE_THRESH and gt_val == self.VAL_FREE:
                    correct_cells += 1

        pct = int((correct_cells / total_cells) * 100)
        self.accuracy_label.config(text=f"Map Fidelity: {pct}%")
        return pct

    # =========================================================================
    # STEP EXECUTION WITH RECOVERY & COLLISION HANDLING
    # =========================================================================
    def single_traversal_step(self):
        fidelity = self.compute_map_fidelity()
        if fidelity >= 88:
            self.status_label.config(text="Status: Map Reconstructed with High Fidelity!", foreground="green")
            self.pause_animation()
            return False

        if not self.current_plan:
            path = self.select_highest_info_gain_target()
            if len(path) > 1:
                self.current_plan = path[1:]
            else:
                self.status_label.config(text="Status: Exploration Complete!", foreground="green")
                self.pause_animation()
                return False

        next_r, next_c = self.current_plan.pop(0)
        prev_r, prev_c = self.actual_pose[0], self.actual_pose[1]

        delta_r = next_r - prev_r
        delta_c = next_c - prev_c

        heading = 0
        if delta_c == 1: heading = 0
        elif delta_r == 1: heading = 90
        elif delta_c == -1: heading = 180
        elif delta_r == -1: heading = 270

        # --- PHYSICAL COLLISION GUARD & RECOVERY ---
        if self.ground_truth[next_r, next_c] == self.VAL_OBSTACLE:
            self.status_label.config(
                text=f"COLLISION AT ({next_r},{next_c})! Stopping & Replanning...",
                foreground="red"
            )
            # 1. Update SLAM map with physical bumper sensor hit
            self.log_odds_map[next_r, next_c] = self.L_MAX

            # 2. Clear invalid plan to force dynamic target re-selection
            self.current_plan.clear()

            # 3. Resync intended SLAM pose to actual physical pose upon collision
            self.intended_pose = list(self.actual_pose)

            # 4. Perform immediate sensor rescan to update local belief map
            raw_sensor_rays = self.read_physical_lidar_sensor()
            self.update_log_odds_map(raw_sensor_rays, self.intended_pose)
            self.redraw_canvases()
            return True

        # --- SAFE MOTION (NO COLLISION) ---
        self.actual_pose = [next_r, next_c, heading]
        self.actual_history.append((next_r, next_c, heading))

        self.perform_template_matching_slam(delta_r, delta_c, heading)
        self.intended_history.append((self.intended_pose[0], self.intended_pose[1], self.intended_pose[2]))

        self.status_label.config(
            text=f"Status: Exploring | Actual: ({self.actual_pose[0]},{self.actual_pose[1]}) | "
                 f"SLAM: ({self.intended_pose[0]},{self.intended_pose[1]})",
            foreground="blue"
        )

        self.redraw_canvases()
        return True

    def start_animation(self):
        if not self.is_animating:
            self.is_animating = True
            self.animation_loop()

    def pause_animation(self):
        self.is_animating = False

    def animation_loop(self):
        if self.is_animating:
            has_more = self.single_traversal_step()
            if has_more:
                self.root.after(self.animation_delay, self.animation_loop)

    # =========================================================================
    # GUI RENDERING: 5 DEDICATED PANELS
    # =========================================================================
    def draw_point_robot(self, canvas, cx, cy, heading_deg=270, color="#4CAF50", label=None):
        r_p = 4
        canvas.create_oval(cx - r_p, cy - r_p, cx + r_p, cy + r_p, fill=color, outline="white", width=1.5)
        arrow_len = self.cell_size * 0.75
        rad = math.radians(heading_deg)
        end_x = cx + arrow_len * math.cos(rad)
        end_y = cy + arrow_len * math.sin(rad)
        canvas.create_line(cx, cy, end_x, end_y, fill=color, width=2, arrow=tk.LAST, arrowshape=(5, 7, 3))
        if label:
            canvas.create_text(cx, cy - 11, text=label, fill=color, font=("Arial", 8, "bold"))

    def redraw_canvases(self):
        probs = self.log_odds_to_probability(self.log_odds_map)

        # PANEL 1: PHYSICAL GROUND TRUTH + LIVE LIDAR
        self.canvas_actual.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size
                fill_color = "#212121" if self.ground_truth[r, c] == self.VAL_OBSTACLE else "#FFFFFF"
                self.canvas_actual.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#E0E0E0")

        ar, ac, ah = self.actual_pose
        robot_cx = (ac + 0.5) * self.cell_size
        robot_cy = (ar + 0.5) * self.cell_size

        raw_rays = self.read_physical_lidar_sensor()
        for angle_deg, dist, _ in raw_rays:
            rad = math.radians(angle_deg)
            ex = robot_cx + dist * self.cell_size * math.cos(rad)
            ey = robot_cy + dist * self.cell_size * math.sin(rad)
            self.canvas_actual.create_line(robot_cx, robot_cy, ex, ey, fill="#00E676", width=1)
            self.canvas_actual.create_oval(ex - 2, ey - 2, ex + 2, ey + 2, fill="#FF5252", outline="")

        self.draw_point_robot(self.canvas_actual, robot_cx, robot_cy, heading_deg=ah, color="#2196F3", label="Actual")

        # PANEL 2: OCCUPANCY PROBABILITY HEATMAP
        self.canvas_prob.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size

                p = probs[r, c]
                if p > 0.52:
                    intensity = int(255 - (p - 0.5) * 2 * 200)
                    fill_color = f"#D3{intensity:02x}{intensity:02x}"
                elif p < 0.48:
                    intensity = int(255 - (0.5 - p) * 2 * 100)
                    fill_color = f"#{intensity:02x}{intensity:02x}FF"
                else:
                    fill_color = "#E0E0E0"

                self.canvas_prob.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#BDBDBD")

        cr_r, cr_c, cr_h = self.intended_pose
        self.draw_point_robot(self.canvas_prob, (cr_c + 0.5) * self.cell_size, (cr_r + 0.5) * self.cell_size, heading_deg=cr_h, color="#FF5722")

        # PANEL 3: SHANNON ENTROPY / UNCERTAINTY MAP
        self.canvas_entropy.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size

                h_val = self.compute_entropy(probs[r, c])
                val_int = int(255 - h_val * 200)
                fill_color = f"#FF{val_int:02x}00" if h_val > 0.1 else "#FFFFFF"

                self.canvas_entropy.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#E0E0E0")

        self.draw_point_robot(self.canvas_entropy, (cr_c + 0.5) * self.cell_size, (cr_r + 0.5) * self.cell_size, heading_deg=cr_h, color="#FF5722")

        # PANEL 4: THRESHOLDED SLAM MAP
        self.canvas_slam.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size

                p = probs[r, c]
                if p >= self.P_OCC_THRESH:
                    fill_color = "#212121"
                elif p <= self.P_FREE_THRESH:
                    fill_color = "#FFFFFF"
                else:
                    fill_color = "#9E9E9E"

                self.canvas_slam.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#BDBDBD")

        self.draw_point_robot(self.canvas_slam, (cr_c + 0.5) * self.cell_size, (cr_r + 0.5) * self.cell_size, heading_deg=cr_h, color="#FF5722", label="SLAM")

        # PANEL 5: ERROR MAP
        self.canvas_diff.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size

                gt_val = self.ground_truth[r, c]
                p = probs[r, c]

                if p >= self.P_OCC_THRESH:
                    est_val = self.VAL_OBSTACLE
                elif p <= self.P_FREE_THRESH:
                    est_val = self.VAL_FREE
                else:
                    est_val = 0

                if est_val == 0:
                    fill_color = "#E0E0E0"
                elif est_val == gt_val:
                    fill_color = "#81C784"
                else:
                    fill_color = "#E57373"

                self.canvas_diff.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#BDBDBD")

        self.draw_point_robot(self.canvas_diff, (ac + 0.5) * self.cell_size, (ar + 0.5) * self.cell_size, heading_deg=ah, color="#2196F3")

    def open_scores_table_window(self):
        if self.scores_window is None or not tk.Toplevel.winfo_exists(self.scores_window):
            self.scores_window = tk.Toplevel(self.root)
            self.scores_window.title("Candidate Scan Correlation Table")
            self.scores_window.geometry("520x390")

            ttk.Label(self.scores_window, text="Candidate Scan Correlations", font=("Arial", 10, "bold")).pack(side=tk.TOP, pady=6)
            frame = ttk.Frame(self.scores_window)
            frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

            cols = ("cand_id", "cand_pose", "score", "status")
            self.scores_tree = ttk.Treeview(frame, columns=cols, show="headings", height=12)

            self.scores_tree.heading("cand_id", text="Cand #")
            self.scores_tree.heading("cand_pose", text="Cand Pose (r, c, θ)")
            self.scores_tree.heading("score", text="Log Likelihood Score")
            self.scores_tree.heading("status", text="Selection")

            self.scores_tree.column("cand_id", width=60, anchor="center")
            self.scores_tree.column("cand_pose", width=160, anchor="center")
            self.scores_tree.column("score", width=140, anchor="center")
            self.scores_tree.column("status", width=130, anchor="center")

            self.scores_tree.tag_configure("max_selected", background="#C8E6C9", foreground="#1B5E20")
            self.scores_tree.tag_configure("normal", background="#FFFFFF")

            scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.scores_tree.yview)
            self.scores_tree.configure(yscroll=scrollbar.set)
            self.scores_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def populate_scores_table_data(self, candidate_rows, best_idx):
        if not self.is_animating:
            self.open_scores_table_window()

        if self.scores_tree and tk.Toplevel.winfo_exists(self.scores_window):
            for item in self.scores_tree.get_children():
                self.scores_tree.delete(item)

            max_item_id = None
            for idx, row in enumerate(candidate_rows):
                is_max = (idx == best_idx)
                status_text = "★ SELECTED MAX" if is_max else "Candidate"
                tag = "max_selected" if is_max else "normal"

                item_id = self.scores_tree.insert(
                    "", tk.END,
                    values=(row["id"], f"({row['pose'][0]}, {row['pose'][1]}, {row['pose'][2]}°)", row["score"], status_text),
                    tags=(tag,)
                )
                if is_max:
                    max_item_id = item_id

            if max_item_id:
                self.scores_tree.see(max_item_id)
                self.scores_tree.selection_set(max_item_id)


if __name__ == "__main__":
    root = tk.Tk()
    app = PointRobot5PanelSLAMGUI(root)
    root.mainloop()