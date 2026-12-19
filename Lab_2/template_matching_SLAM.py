import math
import time
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

class PointRobot3PanelSLAMGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Point-Robot SLAM: Asymmetric Map Generator & Multi-Error Drift Inspector")

        # Grid & Canvas Configuration
        self.rows = 15
        self.cols = 15
        self.canvas_dim = 300
        self.cell_size = self.calculate_cell_size()

        # Node Values: -1 = Obstacle Wall, 0 = Unexplored, 1 = Free Space
        self.VAL_OBSTACLE = -1
        self.VAL_UNKNOWN = 0
        self.VAL_FREE = 1

        # Execution Controls
        self.is_animating = False
        self.animation_delay = 200  # ms
        self.current_plan = []
        self.enable_correction = True

        # Performance Timing Metrics
        self.last_scan_time_ms = 0.0
        self.total_scan_time_ms = 0.0
        self.scan_count = 0

        # Poses: [row, col, heading_deg] (0°=East, 90°=South, 180°=West, 270°=North)
        self.actual_pose = [1, 1, 0]
        self.drifted_pose = [1, 1, 0]   # Uncorrected odometry drift
        self.intended_pose = [1, 1, 0]  # Corrected SLAM pose

        # Traversal Histories
        self.actual_history = []
        self.intended_history = []

        # Table Window Handle
        self.scores_window = None
        self.scores_tree = None

        # Telemetry Metrics
        self.last_spatial_shift = (0, 0)
        self.last_rot_shift = 0
        self.last_score = 0

        # Map Matrices
        self.ground_truth = np.ones((self.rows, self.cols), dtype=int)
        self.slam_map = np.full((self.rows, self.cols), self.VAL_UNKNOWN, dtype=int)

        self.setup_ui()
        self.apply_grid_resize()

    def calculate_cell_size(self):
        return max(8, min(self.canvas_dim // self.rows, self.canvas_dim // self.cols, 24))

    def setup_ui(self):
        # -------------------------------------------------------------
        # TOP CONTROL TOOLBAR - ROW 1: GRID, OBSTACLES & SENSOR RANGE
        # -------------------------------------------------------------
        top_frame1 = ttk.Frame(self.root, padding=4)
        top_frame1.pack(side=tk.TOP, fill=tk.X)

        # Grid Dimension Inputs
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

        # Obstacle Density Slider
        ttk.Label(top_frame1, text="Obstacles:").pack(side=tk.LEFT, padx=2)
        self.coverage_slider = ttk.Scale(
            top_frame1, from_=5, to=35, orient=tk.HORIZONTAL, length=50,
            command=self.update_obstacle_label
        )
        self.coverage_slider.set(18)
        self.coverage_slider.pack(side=tk.LEFT, padx=2)

        self.obs_val_label = ttk.Label(top_frame1, text="18%", width=4, font=("Arial", 8, "bold"))
        self.obs_val_label.pack(side=tk.LEFT, padx=2)

        ttk.Button(top_frame1, text="Generate Asymmetric Map", command=self.generate_asymmetric_obstacles).pack(side=tk.LEFT, padx=3)

        ttk.Separator(top_frame1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        # Sensor Range Slider
        ttk.Label(top_frame1, text="Sensor Range:").pack(side=tk.LEFT, padx=2)
        self.sensor_range_slider = ttk.Scale(
            top_frame1, from_=1, to=20, orient=tk.HORIZONTAL, length=50,
            command=self.update_sensor_label
        )
        self.sensor_range_slider.set(8)
        self.sensor_range_slider.pack(side=tk.LEFT, padx=2)

        self.sensor_val_label = ttk.Label(top_frame1, text="8 cells", width=6, font=("Arial", 8, "bold"))
        self.sensor_val_label.pack(side=tk.LEFT, padx=2)

        ttk.Separator(top_frame1, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=4)

        # Correction & Execution Controls
        self.corr_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top_frame1, text="SLAM Correction", variable=self.corr_var, command=self.toggle_correction).pack(side=tk.LEFT, padx=3)

        ttk.Button(top_frame1, text="Step >>", command=self.single_traversal_step).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_frame1, text="Play", command=self.start_animation).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_frame1, text="Pause", command=self.pause_animation).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_frame1, text="Reset", command=self.reset_traversal).pack(side=tk.LEFT, padx=2)

        # -------------------------------------------------------------
        # TOP CONTROL TOOLBAR - ROW 2: DETERMINISTIC DRIFT OFFSETS
        # -------------------------------------------------------------
        top_frame2 = ttk.LabelFrame(self.root, text="Drift Controls: Deterministic Constant Shift Offsets", padding=4)
        top_frame2.pack(side=tk.TOP, fill=tk.X, padx=10, pady=2)

        # Delta R Offset
        fr_dr = ttk.Frame(top_frame2)
        fr_dr.pack(side=tk.LEFT, padx=5)
        ttk.Label(fr_dr, text="Δr Offset:").pack(side=tk.LEFT)
        self.offset_dr_slider = ttk.Scale(fr_dr, from_=-2, to=2, orient=tk.HORIZONTAL, length=60,
                                          command=lambda v: self.offset_dr_lbl.config(text=f"{int(round(float(v))):+} cell"))
        self.offset_dr_slider.set(1)
        self.offset_dr_slider.pack(side=tk.LEFT)
        self.offset_dr_lbl = ttk.Label(fr_dr, text="+1 cell", width=6, font=("Arial", 8, "bold"))
        self.offset_dr_lbl.pack(side=tk.LEFT)

        ttk.Separator(top_frame2, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=6)

        # Delta C Offset
        fr_dc = ttk.Frame(top_frame2)
        fr_dc.pack(side=tk.LEFT, padx=5)
        ttk.Label(fr_dc, text="Δc Offset:").pack(side=tk.LEFT)
        self.offset_dc_slider = ttk.Scale(fr_dc, from_=-2, to=2, orient=tk.HORIZONTAL, length=60,
                                          command=lambda v: self.offset_dc_lbl.config(text=f"{int(round(float(v))):+} cell"))
        self.offset_dc_slider.set(1)
        self.offset_dc_slider.pack(side=tk.LEFT)
        self.offset_dc_lbl = ttk.Label(fr_dc, text="+1 cell", width=6, font=("Arial", 8, "bold"))
        self.offset_dc_lbl.pack(side=tk.LEFT)

        ttk.Separator(top_frame2, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=6)

        # Delta Theta Offset
        fr_dt = ttk.Frame(top_frame2)
        fr_dt.pack(side=tk.LEFT, padx=5)
        ttk.Label(fr_dt, text="Δθ Offset:").pack(side=tk.LEFT)
        self.offset_dtheta_slider = ttk.Scale(fr_dt, from_=-90, to=90, orient=tk.HORIZONTAL, length=80,
                                              command=lambda v: self.offset_dtheta_lbl.config(text=f"{int(round(float(v)/15.0))*15:+}°"))
        self.offset_dtheta_slider.set(45)
        self.offset_dtheta_slider.pack(side=tk.LEFT)
        self.offset_dtheta_lbl = ttk.Label(fr_dt, text="+45°", width=5, font=("Arial", 8, "bold"))
        self.offset_dtheta_lbl.pack(side=tk.LEFT)

        ttk.Button(top_frame2, text="View Scores Window", command=self.open_scores_table_window).pack(side=tk.RIGHT, padx=5)

        # -------------------------------------------------------------
        # METRICS & TELEMETRY INSPECTOR
        # -------------------------------------------------------------
        status_frame = ttk.LabelFrame(self.root, text="SLAM Exploration & Performance Telemetry", padding=6)
        status_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)

        self.status_label = ttk.Label(status_frame, text="Status: Ready | Information Gain Frontier Active.", font=("Arial", 9, "bold"), foreground="blue")
        self.status_label.pack(side=tk.LEFT, padx=5)

        self.coverage_label = ttk.Label(status_frame, text="Discovered: 0%", font=("Arial", 9, "bold"), foreground="#2E7D32")
        self.coverage_label.pack(side=tk.LEFT, padx=10)

        # Scan Time Display
        self.scan_time_label = ttk.Label(status_frame, text="Total Scan Time: 0.00 ms", font=("Arial", 9, "bold"), foreground="#7B1FA2")
        self.scan_time_label.pack(side=tk.LEFT, padx=10)

        self.corr_label = ttk.Label(status_frame, text="Shift (Δr, Δc, Δθ): (0, 0, 0°) | Match Score: 0", font=("Arial", 9, "bold"), foreground="#D32F2F")
        self.corr_label.pack(side=tk.RIGHT, padx=5)

        # -------------------------------------------------------------
        # 3-PANEL DISPLAY FRAME
        # -------------------------------------------------------------
        display_frame = ttk.Frame(self.root, padding=6)
        display_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Panel 1: World Frame Ground Truth
        p1 = ttk.LabelFrame(display_frame, text="1. Ground Truth Map (World)")
        p1.pack(side=tk.LEFT, padx=4, fill=tk.BOTH, expand=True)
        self.canvas_actual = tk.Canvas(p1, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_actual.pack(padx=4, pady=4)

        # Panel 2: Perceived Map (Raw from Sensor)
        p2 = ttk.LabelFrame(display_frame, text="2. Perceived Map (Raw from Sensor)")
        p2.pack(side=tk.LEFT, padx=4, fill=tk.BOTH, expand=True)
        self.canvas_ego = tk.Canvas(p2, width=self.canvas_dim, height=self.canvas_dim, bg="#212121")
        self.canvas_ego.pack(padx=4, pady=4)

        # Panel 3: Complete Scanned SLAM Map (Global Frame)
        p3 = ttk.LabelFrame(display_frame, text="3. Complete Scanned SLAM Map (Global)")
        p3.pack(side=tk.LEFT, padx=4, fill=tk.BOTH, expand=True)
        self.canvas_global_slam = tk.Canvas(p3, width=self.canvas_dim, height=self.canvas_dim, bg="white")
        self.canvas_global_slam.pack(padx=4, pady=4)

    def update_obstacle_label(self, val):
        self.obs_val_label.config(text=f"{int(float(val))}%")

    def update_sensor_label(self, val):
        self.sensor_val_label.config(text=f"{int(float(val))} cells")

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
        """Generates a highly asymmetric environment 100% deterministically."""
        self.pause_animation()

        # 1. Base outer perimeter
        self.ground_truth = np.ones((self.rows, self.cols), dtype=int)
        self.ground_truth[0, :] = self.VAL_OBSTACLE
        self.ground_truth[-1, :] = self.VAL_OBSTACLE
        self.ground_truth[:, 0] = self.VAL_OBSTACLE
        self.ground_truth[:, -1] = self.VAL_OBSTACLE

        # 2. Diagonal corner cuts
        diag_size = max(2, min(self.rows, self.cols) // 4)
        for i in range(diag_size):
            r = i
            c_start = self.cols - 1 - (diag_size - i)
            for c in range(c_start, self.cols):
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    self.ground_truth[r, c] = self.VAL_OBSTACLE

        # Bottom-Right Corner: Stepped staircase profile
        step_size = max(2, min(self.rows, self.cols) // 4)
        for i in range(step_size):
            r = self.rows - 1 - i
            c_start = self.cols - 1 - (i + 1)
            for c in range(c_start, self.cols):
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    self.ground_truth[r, c] = self.VAL_OBSTACLE

        # Bottom-Left Corner: Asymmetric offset nook
        for r in range(self.rows - step_size, self.rows - 1):
            for c in range(1, max(2, step_size - 1)):
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    self.ground_truth[r, c] = self.VAL_OBSTACLE

        # Top-Left Corner: Chamfer block
        if self.rows > 6 and self.cols > 6:
            self.ground_truth[0, 2] = self.VAL_OBSTACLE
            self.ground_truth[2, 0] = self.VAL_OBSTACLE

        # 3. Off-center structural partitions
        h_partition = max(2, self.rows // 3)
        gap_col = max(2, (3 * self.cols) // 4)
        for c in range(1, self.cols - 1):
            if c != gap_col and c != (gap_col - 1) and self.ground_truth[h_partition, c] != self.VAL_OBSTACLE:
                self.ground_truth[h_partition, c] = self.VAL_OBSTACLE

        v_partition = max(2, (2 * self.cols) // 5)
        gap_row = max(h_partition + 2, (5 * self.rows) // 6)
        for r in range(h_partition + 1, self.rows - 1):
            if r != gap_row and self.ground_truth[r, v_partition] != self.VAL_OBSTACLE:
                self.ground_truth[r, v_partition] = self.VAL_OBSTACLE

        # 4. Guarantee start area at (1, 1) is open
        for r_s in range(1, min(3, self.rows - 1)):
            for c_s in range(1, min(3, self.cols - 1)):
                self.ground_truth[r_s, c_s] = self.VAL_FREE

        # 5. Populate internal obstacles deterministically by fixed stride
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
        self.slam_map = np.full((self.rows, self.cols), self.VAL_UNKNOWN, dtype=int)

        self.last_scan_time_ms = 0.0
        self.total_scan_time_ms = 0.0
        self.scan_count = 0

        sr, sc = 1, 1
        self.actual_pose = [sr, sc, 0]
        self.drifted_pose = [sr, sc, 0]
        self.intended_pose = [sr, sc, 0]
        self.actual_history = [(sr, sc, 0)]
        self.intended_history = [(sr, sc, 0)]
        self.last_spatial_shift = (0, 0)
        self.last_rot_shift = 0
        self.last_score = 0

        t0 = time.perf_counter()
        self.update_slam_map_belief(self.actual_pose)
        t1 = time.perf_counter()

        init_time_ms = (t1 - t0) * 1000.0
        self.total_scan_time_ms = init_time_ms
        self.scan_count = 1

        self.scan_time_label.config(text=f"Total Scan Time: {self.total_scan_time_ms:.2f} ms")
        self.status_label.config(text="Status: Ready | Information Gain Frontier Active.", foreground="blue")
        self.corr_label.config(text="Shift (Δr, Δc, Δθ): (0, 0, 0°) | Match Score: 0")
        self.redraw_canvases()

    def simulate_full_map_scan(self, pose):
        scan = np.full((self.rows, self.cols), self.VAL_UNKNOWN, dtype=int)
        r_robot, c_robot, heading_deg = pose
        max_range_cells = float(self.sensor_range_slider.get())

        if 0 <= r_robot < self.rows and 0 <= c_robot < self.cols:
            scan[r_robot, c_robot] = self.VAL_FREE

        for ray_angle in range(0, 360, 3):
            angle_deg = (heading_deg + ray_angle) % 360
            rad = math.radians(angle_deg)
            dr = math.sin(rad)
            dc = math.cos(rad)

            curr_r = float(r_robot) + 0.5
            curr_c = float(c_robot) + 0.5

            max_steps = int(max_range_cells * 2)
            for step in range(max_steps):
                curr_r += dr * 0.5
                curr_c += dc * 0.5

                dist_from_robot = math.hypot(curr_r - (r_robot + 0.5), curr_c - (c_robot + 0.5))
                if dist_from_robot > max_range_cells:
                    break

                cell_r = int(math.floor(curr_r))
                cell_c = int(math.floor(curr_c))

                if cell_r < 0 or cell_r >= self.rows or cell_c < 0 or cell_c >= self.cols:
                    break

                if self.ground_truth[cell_r, cell_c] == self.VAL_OBSTACLE:
                    scan[cell_r, cell_c] = self.VAL_OBSTACLE
                    break
                else:
                    scan[cell_r, cell_c] = self.VAL_FREE
        return scan

    def compute_match_score(self, actual_scan, template_scan):
        obs_actual = (actual_scan == self.VAL_OBSTACLE)
        free_actual = (actual_scan == self.VAL_FREE)

        obs_temp = (template_scan == self.VAL_OBSTACLE)
        free_temp = (template_scan == self.VAL_FREE)

        obs_matches = np.sum(obs_actual & obs_temp) * 5
        free_matches = np.sum(free_actual & free_temp) * 1
        mismatches = np.sum((obs_actual & free_temp) | (free_actual & obs_temp)) * -10

        return int(obs_matches + free_matches + mismatches)

    def compute_information_gain(self, candidate_cell):
        cand_r, cand_c = candidate_cell
        simulated_scan = self.simulate_full_map_scan((cand_r, cand_c, 0))
        unexplored_revealed = np.logical_and(self.slam_map == self.VAL_UNKNOWN, simulated_scan != self.VAL_UNKNOWN)
        return int(np.sum(unexplored_revealed))

    def select_highest_info_gain_target(self):
        curr_r, curr_c, _ = self.intended_pose

        reachable = []
        queue = [(curr_r, curr_c)]
        visited = {(curr_r, curr_c)}

        while queue:
            r, c = queue.pop(0)
            reachable.append((r, c))
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if self.slam_map[nr, nc] == self.VAL_FREE and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append((nr, nc))

        best_target = None
        max_info_gain = 0
        min_path_len = float('inf')

        for cand_cell in reachable:
            gain = self.compute_information_gain(cand_cell)
            if gain > 0:
                path = self.find_bfs_path((curr_r, curr_c), cand_cell)
                if path:
                    dist = len(path)
                    if gain > max_info_gain or (gain == max_info_gain and dist < min_path_len):
                        max_info_gain = gain
                        min_path_len = dist
                        best_target = cand_cell

        if best_target:
            return self.find_bfs_path((curr_r, curr_c), best_target)
        return []

    def find_bfs_path(self, start, goal):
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
                    if self.slam_map[nr, nc] == self.VAL_FREE and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append(path + [(nr, nc)])
        return []

    def perform_template_matching_slam(self, delta_r, delta_c, intended_heading):
        t_start = time.perf_counter()

        # Direct Constant Drift Offsets (No Randomness)
        offset_r = int(round(self.offset_dr_slider.get()))
        offset_c = int(round(self.offset_dc_slider.get()))
        offset_theta = int(round(self.offset_dtheta_slider.get() / 15.0)) * 15

        raw_drift_r = max(1, min(self.rows - 2, self.intended_pose[0] + delta_r + offset_r))
        raw_drift_c = max(1, min(self.cols - 2, self.intended_pose[1] + delta_c + offset_c))
        drifted_heading = (intended_heading + offset_theta) % 360

        self.drifted_pose = [raw_drift_r, raw_drift_c, drifted_heading]

        # Sensor Measurement
        actual_scan = self.simulate_full_map_scan(self.actual_pose)

        # Search Window Grid
        search_range_r = max(2, abs(offset_r))
        search_range_c = max(2, abs(offset_c))
        dtheta_search_steps = [0, -90, -45, -30, -15, 15, 30, 45, 90]

        candidate_rows_data = []
        candidate_poses = []

        cand_idx = 1
        for dr in range(-search_range_r, search_range_r + 1):
            for dc in range(-search_range_c, search_range_c + 1):
                for dtheta in dtheta_search_steps:
                    cand_r = self.drifted_pose[0] + dr
                    cand_c = self.drifted_pose[1] + dc
                    cand_h = (self.drifted_pose[2] + dtheta) % 360

                    if 0 <= cand_r < self.rows and 0 <= cand_c < self.cols:
                        template = self.simulate_full_map_scan((cand_r, cand_c, cand_h))
                        score = self.compute_match_score(actual_scan, template)

                        candidate_poses.append((cand_r, cand_c, cand_h))

                        candidate_rows_data.append({
                            "id": cand_idx,
                            "dr": dr,
                            "dc": dc,
                            "dtheta": dtheta,
                            "pose": f"({cand_r}, {cand_c}, {cand_h}°)",
                            "score": score
                        })
                        cand_idx += 1

        # Select Best Candidate Deterministically
        if self.enable_correction and candidate_rows_data:
            max_score = max(item["score"] for item in candidate_rows_data)
            top_candidates = [item for item in candidate_rows_data if item["score"] == max_score]

            best_cand = min(
                top_candidates,
                key=lambda c: (c["dr"]**2 + c["dc"]**2, abs(c["dtheta"]))
            )

            best_idx = candidate_rows_data.index(best_cand)
            corrected_r, corrected_c, corrected_h = candidate_poses[best_idx]
            self.intended_pose = [corrected_r, corrected_c, corrected_h]
            self.last_score = best_cand["score"]

            best_dr = best_cand["dr"]
            best_dc = best_cand["dc"]
            best_dtheta = best_cand["dtheta"]

            self.populate_scores_table_data(candidate_rows_data, best_idx)
        else:
            self.intended_pose = list(self.drifted_pose)
            self.last_score = self.compute_match_score(actual_scan, self.simulate_full_map_scan(self.drifted_pose))
            best_dr, best_dc, best_dtheta = 0, 0, 0

        self.last_spatial_shift = (best_dr, best_dc)
        self.last_rot_shift = best_dtheta

        self.update_slam_map_belief(self.intended_pose)

        t_end = time.perf_counter()
        elapsed_ms = (t_end - t_start) * 1000.0

        self.last_scan_time_ms = elapsed_ms
        self.total_scan_time_ms += elapsed_ms
        self.scan_count += 1

        self.scan_time_label.config(
            text=f"Total Scan Time: {self.total_scan_time_ms:.2f} ms | Step: {elapsed_ms:.2f} ms"
        )
        self.corr_label.config(
            text=f"Shift (Δr, Δc, Δθ): ({best_dr}, {best_dc}, {best_dtheta}°) | Match Score: {self.last_score}"
        )

    def open_scores_table_window(self):
        if self.scores_window is None or not tk.Toplevel.winfo_exists(self.scores_window):
            self.scores_window = tk.Toplevel(self.root)
            self.scores_window.title("SLAM Candidate Evaluation Table")
            self.scores_window.geometry("520x390")

            header = ttk.Label(
                self.scores_window, 
                text="Candidate Template Evaluation (Highlighted Row = Selected MAX Score)", 
                font=("Arial", 10, "bold")
            )
            header.pack(side=tk.TOP, pady=6)

            frame = ttk.Frame(self.scores_window)
            frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

            cols = ("cand_id", "cand_pose", "score", "status")
            self.scores_tree = ttk.Treeview(frame, columns=cols, show="headings", height=12)

            self.scores_tree.heading("cand_id", text="Cand #")
            self.scores_tree.heading("cand_pose", text="Cand Pose (r, c, θ)")
            self.scores_tree.heading("score", text="Match Score")
            self.scores_tree.heading("status", text="Selection")

            self.scores_tree.column("cand_id", width=70, anchor="center")
            self.scores_tree.column("cand_pose", width=170, anchor="center")
            self.scores_tree.column("score", width=110, anchor="center")
            self.scores_tree.column("status", width=140, anchor="center")

            self.scores_tree.tag_configure("max_selected", background="#C8E6C9", foreground="#1B5E20")
            self.scores_tree.tag_configure("normal", background="#FFFFFF")

            scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.scores_tree.yview)
            self.scores_tree.configure(yscroll=scrollbar.set)

            self.scores_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        else:
            self.scores_window.lift()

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
                    values=(row["id"], row["pose"], row["score"], status_text),
                    tags=(tag,)
                )

                if is_max:
                    max_item_id = item_id

            if max_item_id:
                self.scores_tree.see(max_item_id)
                self.scores_tree.selection_set(max_item_id)

    def update_slam_map_belief(self, pose):
        scan = self.simulate_full_map_scan(pose)
        for r in range(self.rows):
            for c in range(self.cols):
                if scan[r, c] != self.VAL_UNKNOWN:
                    self.slam_map[r, c] = scan[r, c]

        known_count = np.count_nonzero(self.slam_map != self.VAL_UNKNOWN)
        total_cells = self.rows * self.cols
        pct = int((known_count / total_cells) * 100)
        self.coverage_label.config(text=f"Discovered: {pct}%")

    def is_map_fully_explored(self):
        sr, sc, _ = self.actual_pose
        queue = [(sr, sc)]
        reachable = {(sr, sc)}
        while queue:
            r, c = queue.pop(0)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if self.ground_truth[nr, nc] != self.VAL_OBSTACLE and (nr, nc) not in reachable:
                        reachable.add((nr, nc))
                        queue.append((nr, nc))

        for r, c in reachable:
            if self.slam_map[r, c] == self.VAL_UNKNOWN:
                return False
        return True

    def single_traversal_step(self):
        if self.is_map_fully_explored():
            self.status_label.config(
                text=f"Status: Map Fully Explored! Total Scan Processing Time: {self.total_scan_time_ms:.2f} ms", 
                foreground="green"
            )
            self.pause_animation()
            return False

        if not self.current_plan:
            path = self.select_highest_info_gain_target()
            if len(path) > 1:
                self.current_plan = path[1:]
            else:
                self.status_label.config(
                    text=f"Status: Exploration Complete! Total Scan Processing Time: {self.total_scan_time_ms:.2f} ms", 
                    foreground="green"
                )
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

        self.actual_pose = [next_r, next_c, heading]
        self.actual_history.append((next_r, next_c, heading))

        self.perform_template_matching_slam(delta_r, delta_c, heading)
        self.intended_history.append((self.intended_pose[0], self.intended_pose[1], self.intended_pose[2]))

        self.status_label.config(
            text=f"Status: Exploring | Actual: ({self.actual_pose[0]},{self.actual_pose[1]},{self.actual_pose[2]}°) | "
                 f"SLAM: ({self.intended_pose[0]},{self.intended_pose[1]},{self.intended_pose[2]}°)", 
            foreground="blue"
        )

        self.redraw_canvases()

        if self.is_map_fully_explored():
            self.status_label.config(
                text=f"Status: Map Fully Explored! Total Scan Processing Time: {self.total_scan_time_ms:.2f} ms", 
                foreground="green"
            )
            self.pause_animation()
            return False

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

    def world_to_ego_screen(self, r, c, robot_r, robot_c, heading_deg, center_x, center_y):
        theta_rad = math.radians(heading_deg)
        alpha = -theta_rad - (math.pi / 2.0)

        dc = c - robot_c
        dr = r - robot_r

        rot_dc = dc * math.cos(alpha) - dr * math.sin(alpha)
        rot_dr = dc * math.sin(alpha) + dr * math.cos(alpha)

        sx = center_x + rot_dc * self.cell_size
        sy = center_y + rot_dr * self.cell_size
        return sx, sy

    def draw_point_robot(self, canvas, cx, cy, heading_deg=270, color="#4CAF50", is_ego=False, label=None):
        point_radius = 4
        canvas.create_oval(cx - point_radius, cy - point_radius, cx + point_radius, cy + point_radius, fill=color, outline="white", width=1.5)

        arrow_len = self.cell_size * 0.75
        if is_ego:
            end_x = cx
            end_y = cy - arrow_len
        else:
            rad = math.radians(heading_deg)
            end_x = cx + arrow_len * math.cos(rad)
            end_y = cy + arrow_len * math.sin(rad)

        canvas.create_line(cx, cy, end_x, end_y, fill=color, width=2, arrow=tk.LAST, arrowshape=(5, 7, 3))
        if label:
            canvas.create_text(cx, cy - 11, text=label, fill=color, font=("Arial", 8, "bold"))

    def redraw_canvases(self):
        center_x = self.canvas_dim / 2.0
        center_y = self.canvas_dim / 2.0

        # PANEL 1: GROUND TRUTH
        self.canvas_actual.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size
                fill_color = "#212121" if self.ground_truth[r, c] == self.VAL_OBSTACLE else "#FFFFFF"
                self.canvas_actual.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#E0E0E0")

        for i in range(len(self.actual_history) - 1):
            r1, c1, _ = self.actual_history[i]
            r2, c2, _ = self.actual_history[i+1]
            x1, y1 = (c1 + 0.5) * self.cell_size, (r1 + 0.5) * self.cell_size
            x2, y2 = (c2 + 0.5) * self.cell_size, (r2 + 0.5) * self.cell_size
            self.canvas_actual.create_line(x1, y1, x2, y2, fill="#4CAF50", width=2)

        dr_r, dr_c, dr_h = self.drifted_pose
        drift_cx = (dr_c + 0.5) * self.cell_size
        drift_cy = (dr_r + 0.5) * self.cell_size
        self.draw_point_robot(self.canvas_actual, drift_cx, drift_cy, heading_deg=dr_h, color="#E91E63", label="Drift")

        cr_r, cr_c, cr_h = self.intended_pose
        corr_cx = (cr_c + 0.5) * self.cell_size
        corr_cy = (cr_r + 0.5) * self.cell_size

        if (drift_cx, drift_cy) != (corr_cx, corr_cy):
            self.canvas_actual.create_line(
                drift_cx, drift_cy, corr_cx, corr_cy, 
                fill="#00BCD4", width=2, arrow=tk.LAST, arrowshape=(6, 8, 3)
            )

        ar, ac, ah = self.actual_pose
        robot_cx = (ac + 0.5) * self.cell_size
        robot_cy = (ar + 0.5) * self.cell_size
        self.draw_point_robot(self.canvas_actual, robot_cx, robot_cy, heading_deg=ah, color="#4CAF50", label="Actual")

        # PANEL 2: PERCEIVED (ROBOT EGO FRAME)
        self.canvas_ego.delete("all")

        er, ec, eh = self.intended_pose
        robot_r_center = er + 0.5
        robot_c_center = ec + 0.5

        for r in range(self.rows):
            for c in range(self.cols):
                p1 = self.world_to_ego_screen(r, c, robot_r_center, robot_c_center, eh, center_x, center_y)
                p2 = self.world_to_ego_screen(r, c + 1, robot_r_center, robot_c_center, eh, center_x, center_y)
                p3 = self.world_to_ego_screen(r + 1, c + 1, robot_r_center, robot_c_center, eh, center_x, center_y)
                p4 = self.world_to_ego_screen(r + 1, c, robot_r_center, robot_c_center, eh, center_x, center_y)

                s_val = self.slam_map[r, c]
                if s_val == self.VAL_OBSTACLE:
                    fill_color = "#D32F2F"
                elif s_val == self.VAL_FREE:
                    fill_color = "#E8F5E9"
                else:
                    fill_color = "#121212"

                poly_pts = [p1[0], p1[1], p2[0], p2[1], p3[0], p3[1], p4[0], p4[1]]
                self.canvas_ego.create_polygon(poly_pts, fill=fill_color, outline="#424242")

        for i in range(len(self.intended_history) - 1):
            r1, c1, _ = self.intended_history[i]
            r2, c2, _ = self.intended_history[i+1]
            sx1, sy1 = self.world_to_ego_screen(r1 + 0.5, c1 + 0.5, robot_r_center, robot_c_center, eh, center_x, center_y)
            sx2, sy2 = self.world_to_ego_screen(r2 + 0.5, c2 + 0.5, robot_r_center, robot_c_center, eh, center_x, center_y)
            self.canvas_ego.create_line(sx1, sy1, sx2, sy2, fill="#FF9800", width=2)

        drift_sx, drift_sy = self.world_to_ego_screen(dr_r + 0.5, dr_c + 0.5, robot_r_center, robot_c_center, eh, center_x, center_y)
        if (drift_sx, drift_sy) != (center_x, center_y):
            rel_drift_h = (dr_h - eh + 270) % 360
            self.draw_point_robot(self.canvas_ego, drift_sx, drift_sy, heading_deg=rel_drift_h, color="#E91E63", label="Drift")
            self.canvas_ego.create_line(drift_sx, drift_sy, center_x, center_y, fill="#00BCD4", width=2, arrow=tk.LAST)

        self.draw_point_robot(self.canvas_ego, center_x, center_y, heading_deg=270, color="#FF5722", is_ego=True, label="Corrected")

        # PANEL 3: GLOBAL SLAM MAP
        self.canvas_global_slam.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size
                s_val = self.slam_map[r, c]

                if s_val == self.VAL_OBSTACLE:
                    fill_color = "#D32F2F"
                elif s_val == self.VAL_FREE:
                    fill_color = "#E8F5E9"
                else:
                    fill_color = "#424242"

                self.canvas_global_slam.create_rectangle(x1, y1, x2, y2, fill=fill_color, outline="#BDBDBD")

        for i in range(len(self.intended_history) - 1):
            r1, c1, _ = self.intended_history[i]
            r2, c2, _ = self.intended_history[i+1]
            x1, y1 = (c1 + 0.5) * self.cell_size, (r1 + 0.5) * self.cell_size
            x2, y2 = (c2 + 0.5) * self.cell_size, (r2 + 0.5) * self.cell_size
            self.canvas_global_slam.create_line(x1, y1, x2, y2, fill="#FF9800", width=2)

        self.draw_point_robot(self.canvas_global_slam, corr_cx, corr_cy, heading_deg=cr_h, color="#FF5722", label="SLAM")


if __name__ == "__main__":
    root = tk.Tk()
    app = PointRobot3PanelSLAMGUI(root)
    root.mainloop()