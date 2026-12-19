import math
import heapq
import random
import tkinter as tk
from tkinter import ttk
import numpy as np

# Log-Odds Probability Setup
P_PRIOR, P_FREE, P_OCC = 0.5, 0.2, 0.8

def prob_to_log_odds(p):
    return math.log(p / (1.0 - p))

def log_odds_to_prob(l):
    return 1.0 / (1.0 + math.exp(-l))

L_FREE = prob_to_log_odds(P_FREE)
L_OCC = prob_to_log_odds(P_OCC)

def astar_search(grid_prob, start, goal, rows, cols):
    """A* pathfinding over navigable belief map grid."""
    if start == goal:
        return [start]
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0.0}
    
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path
            
        r, c = current
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if grid_prob[nr, nc] < 0.6 or (nr, nc) == goal:
                    dist = math.hypot(dr, dc)
                    tentative_g = g_score[current] + dist
                    neighbor = (nr, nc)
                    if tentative_g < g_score.get(neighbor, float('inf')):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + math.hypot(nr - goal[0], nc - goal[1])
                        heapq.heappush(open_set, (f_score, neighbor))
    return None

class LegendMultiPanelSim:
    def __init__(self, root, rows=16, cols=16):
        self.root = root
        self.root.title("3-Panel Perception & Mapping Simulator (Bounded Error Model)")
        self.root.geometry("1100x740")
        self.root.minsize(1000, 700)
        
        self.rows = rows
        self.cols = cols
        
        # Ground Truth & Perception Grids
        self.ground_truth = np.zeros((rows, cols), dtype=int)
        self.init_ground_truth()
        
        self.log_odds_map = np.zeros((rows, cols), dtype=float)
        self.perceived_grid = np.zeros((rows, cols), dtype=int)
        self.unreachable_frontiers = set()
        
        start_x, start_y = cols / 2.0, rows / 2.0
        self.true_pose = [start_x, start_y, 0.0]
        self.est_pose = [start_x, start_y, 0.0]
        
        self.setup_gui()
        self.update_mapping()
        self.refresh_frontier_table()
        self.draw_all()

    def init_ground_truth(self):
        self.ground_truth[0, :] = 1
        self.ground_truth[-1, :] = 1
        self.ground_truth[:, 0] = 1
        self.ground_truth[:, -1] = 1
        self.ground_truth[3:7, 5] = 1
        self.ground_truth[9, 2:9] = 1
        self.ground_truth[4:12, 12] = 1

    def setup_gui(self):
        # Main Layout Frame
        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 1. On-Screen Visual Legend Frame
        legend_frame = ttk.LabelFrame(main_frame, text=" Color Legend & Map Key ", padding=4)
        legend_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=(0, 5))
        
        legend_items = [
            ("Panel 1: Ground Truth", [("White", "Free"), ("Black", "Obstacle"), ("Blue", "True Pose")]),
            ("Panel 2: Errored Scan", [("#E0E0E0", "Unseen"), ("#C8E6C9", "Perceived Free"), ("#E53935", "Perceived Wall")]),
            ("Panel 3: Belief Map", [("#FF9999", "Active Frontier"), ("#FFD700", "Unreachable Frontier"), ("Orange", "Est Pose")])
        ]

        for p_title, items in legend_items:
            sub_f = ttk.Frame(legend_frame)
            sub_f.pack(side=tk.LEFT, expand=True, padx=5)
            ttk.Label(sub_f, text=p_title, font=('Helvetica', 8, 'bold')).pack(anchor=tk.W)
            
            item_f = ttk.Frame(sub_f)
            item_f.pack(anchor=tk.W)
            for color, desc in items:
                box_lbl = tk.Label(item_f, text="  ", bg=color, relief="solid", bd=1)
                box_lbl.pack(side=tk.LEFT, padx=(4, 2))
                text_lbl = ttk.Label(item_f, text=desc, font=('Helvetica', 8))
                text_lbl.pack(side=tk.LEFT, padx=(0, 6))

        # 2. Top Container for 3 Map Canvases
        top_container = ttk.Frame(main_frame)
        top_container.pack(side=tk.TOP, fill=tk.BOTH, expand=False, padx=5, pady=2)
        
        canvas_width, canvas_height = 280, 280
        
        frame_gt = ttk.LabelFrame(top_container, text=" Panel 1: Ground Truth ", padding=4)
        frame_gt.pack(side=tk.LEFT, expand=True, padx=5)
        self.canvas_gt = tk.Canvas(frame_gt, width=canvas_width, height=canvas_height, bg="white", highlightthickness=0)
        self.canvas_gt.pack()

        frame_perc = ttk.LabelFrame(top_container, text=" Panel 2: Errored Perception ", padding=4)
        frame_perc.pack(side=tk.LEFT, expand=True, padx=5)
        self.canvas_perc = tk.Canvas(frame_perc, width=canvas_width, height=canvas_height, bg="white", highlightthickness=0)
        self.canvas_perc.pack()

        frame_belief = ttk.LabelFrame(top_container, text=" Panel 3: Belief Map ", padding=4)
        frame_belief.pack(side=tk.LEFT, expand=True, padx=5)
        self.canvas_belief = tk.Canvas(frame_belief, width=canvas_width, height=canvas_height, bg="white", highlightthickness=0)
        self.canvas_belief.pack()

        # 3. Bottom Container: Metrics (Left), Table (Middle), Controls (Right)
        bottom_container = ttk.Frame(main_frame)
        bottom_container.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=5, pady=(5, 0))

        # --- Left Panel: Pose Error Metrics ---
        left_metrics_frame = ttk.LabelFrame(bottom_container, text=" Pose Error Metrics ", padding=6)
        left_metrics_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 5))
        left_metrics_frame.config(width=220)
        
        self.lbl_col_err = ttk.Label(left_metrics_frame, text="Col Error (Δx): +0.00", font=('Courier', 8, 'bold'))
        self.lbl_col_err.pack(anchor=tk.W, pady=1)
        
        self.lbl_row_err = ttk.Label(left_metrics_frame, text="Row Error (Δy): +0.00", font=('Courier', 8, 'bold'))
        self.lbl_row_err.pack(anchor=tk.W, pady=1)
        
        self.lbl_dist_err = ttk.Label(left_metrics_frame, text="Pos Shift: 0.00 units", font=('Courier', 8, 'bold'))
        self.lbl_dist_err.pack(anchor=tk.W, pady=1)
        
        self.lbl_rot_err = ttk.Label(left_metrics_frame, text="Heading Error: +0.00°", font=('Courier', 8, 'bold'))
        self.lbl_rot_err.pack(anchor=tk.W, pady=1)

        ttk.Separator(left_metrics_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        self.lbl_pos_prob_txt = ttk.Label(left_metrics_frame, text="Pos Err: 0% [0, 0]", font=('Courier', 8))
        self.lbl_pos_prob_txt.pack(anchor=tk.W, pady=1)

        self.lbl_rot_prob_txt = ttk.Label(left_metrics_frame, text="Rot Err: 0% [0, 0]", font=('Courier', 8))
        self.lbl_rot_prob_txt.pack(anchor=tk.W, pady=1)

        self.lbl_sns_prob_txt = ttk.Label(left_metrics_frame, text="Sns Err: 0% [0, 0]", font=('Courier', 8))
        self.lbl_sns_prob_txt.pack(anchor=tk.W, pady=1)

        # --- Middle Panel: Frontier Calculation Table ---
        middle_table_frame = ttk.LabelFrame(bottom_container, text=" Frontier Ranking ", padding=6)
        middle_table_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        columns = ("rank", "cell", "a_cell", "d_cell", "score")
        self.score_table = ttk.Treeview(middle_table_frame, columns=columns, show="headings", height=6)
        self.score_table.heading("rank", text="Rank")
        self.score_table.heading("cell", text="Cell(r,c)")
        self.score_table.heading("a_cell", text="a_cell")
        self.score_table.heading("d_cell", text="d_cell")
        self.score_table.heading("score", text="Score")
        
        for c, w in [("rank", 35), ("cell", 55), ("a_cell", 45), ("d_cell", 45), ("score", 50)]:
            self.score_table.column(c, width=w, anchor=tk.CENTER)
        self.score_table.pack(fill=tk.BOTH, expand=True)

        # --- Right Panel: Bounded Error Controls (Compact Layout) ---
        right_ctrl_frame = ttk.LabelFrame(bottom_container, text=" Bounded Error Controls ", padding=6)
        right_ctrl_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False, padx=(5, 0))

        # Helper to make compact sliders
        def create_slider(parent, label_text, from_val, to_val, init_val):
            f = ttk.Frame(parent)
            f.pack(fill=tk.X, pady=1)
            ttk.Label(f, text=label_text, width=14, anchor=tk.W, font=('Helvetica', 8)).pack(side=tk.LEFT)
            var = tk.DoubleVar(value=init_val)
            lbl = ttk.Label(f, text=f"{init_val:.2f}", width=5, anchor=tk.E, font=('Helvetica', 8))
            def on_scroll(v):
                lbl.config(text=f"{float(v):.2f}")
                self.update_error_metrics()
            scale = ttk.Scale(f, from_=from_val, to=to_val, variable=var, command=on_scroll)
            scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            lbl.pack(side=tk.RIGHT)
            return var

        # Notebook / Tabbed layout for clean slider organization
        control_tabs = ttk.Notebook(right_ctrl_frame)
        control_tabs.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        tab_pos = ttk.Frame(control_tabs, padding=4)
        tab_rot = ttk.Frame(control_tabs, padding=4)
        tab_sns = ttk.Frame(control_tabs, padding=4)

        control_tabs.add(tab_pos, text=" Position ")
        control_tabs.add(tab_rot, text=" Heading ")
        control_tabs.add(tab_sns, text=" Sensor ")

        # Tab 1: Position Error
        self.pos_p_err_var = create_slider(tab_pos, "Error Prob (P):", 0.0, 1.0, 0.40)
        self.pos_lower_var = create_slider(tab_pos, "Lower Bound (L):", -0.5, 0.0, -0.25)
        self.pos_upper_var = create_slider(tab_pos, "Upper Bound (U):", 0.0, 0.5, 0.25)

        # Tab 2: Rotation Error
        self.rot_p_err_var = create_slider(tab_rot, "Error Prob (P):", 0.0, 1.0, 0.30)
        self.rot_lower_var = create_slider(tab_rot, "Lower (deg):", -20.0, 0.0, -10.0)
        self.rot_upper_var = create_slider(tab_rot, "Upper (deg):", 0.0, 20.0, 10.0)

        # Tab 3: Sensor Error & Range
        self.sns_p_err_var = create_slider(tab_sns, "Error Prob (P):", 0.0, 1.0, 0.35)
        self.sns_lower_var = create_slider(tab_sns, "Lower Bound:", -0.5, 0.0, -0.30)
        self.sns_upper_var = create_slider(tab_sns, "Upper Bound:", 0.0, 0.5, 0.30)
        self.sensor_range_var = create_slider(tab_sns, "Max Range (cell):", 2.0, 8.0, 5.0)

        # Action Buttons
        btn_f = ttk.Frame(right_ctrl_frame)
        btn_f.pack(fill=tk.X, pady=(2, 0))
        ttk.Button(btn_f, text="Step Frontier", command=self.step_frontier).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_f, text="Auto Run", command=self.auto_run).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    def sample_bounded_error(self, p_error, lower_bound, upper_bound):
        if p_error <= 0.0 or lower_bound >= upper_bound:
            return 0.0
        if random.random() < p_error:
            return random.uniform(lower_bound, upper_bound)
        return 0.0

    def update_error_metrics(self):
        col_err = self.est_pose[0] - self.true_pose[0]
        row_err = self.est_pose[1] - self.true_pose[1]
        dist_err = math.hypot(col_err, row_err)
        
        rot_err_deg = math.degrees(self.est_pose[2] - self.true_pose[2])
        rot_err_deg = (rot_err_deg + 180) % 360 - 180
        
        self.lbl_col_err.config(text=f"Col Error (Δx): {col_err:+.2f}")
        self.lbl_row_err.config(text=f"Row Error (Δy): {row_err:+.2f}")
        self.lbl_dist_err.config(text=f"Pos Shift: {dist_err:.2f} units")
        self.lbl_rot_err.config(text=f"Heading Error: {rot_err_deg:+.2f}°")

        pos_p_pct = self.pos_p_err_var.get() * 100.0
        rot_p_pct = self.rot_p_err_var.get() * 100.0
        sns_p_pct = self.sns_p_err_var.get() * 100.0

        self.lbl_pos_prob_txt.config(
            text=f"Pos: {pos_p_pct:.0f}% [{self.pos_lower_var.get():.2f}, {self.pos_upper_var.get():.2f}]"
        )
        self.lbl_rot_prob_txt.config(
            text=f"Rot: {rot_p_pct:.0f}% [{self.rot_lower_var.get():.0f}°, {self.rot_upper_var.get():.0f}°]"
        )
        self.lbl_sns_prob_txt.config(
            text=f"Sns: {sns_p_pct:.0f}% [{self.sns_lower_var.get():.2f}, {self.sns_upper_var.get():.2f}]"
        )

    def raycast_ground_truth(self, x, y, angle_rad, max_range):
        step_size = 0.1
        dist = 0.0
        while dist < max_range:
            cx, cy = int(x + dist * math.cos(angle_rad)), int(y + dist * math.sin(angle_rad))
            if 0 <= cx < self.cols and 0 <= cy < self.rows:
                if self.ground_truth[cy, cx] == 1:
                    return dist, True
            else:
                return dist, True
            dist += step_size
        return max_range, False

    def update_mapping(self):
        max_range = self.sensor_range_var.get()
        sns_p = self.sns_p_err_var.get()
        sns_l, sns_u = self.sns_lower_var.get(), self.sns_upper_var.get()
        
        rot_p = self.rot_p_err_var.get()
        rot_l_rad = math.radians(self.rot_lower_var.get())
        rot_u_rad = math.radians(self.rot_upper_var.get())
        
        num_rays = 36
        est_x, est_y, est_th = self.est_pose
        true_x, true_y, true_th = self.true_pose

        self.perceived_grid.fill(0)

        for i in range(num_rays):
            rel_angle = (2.0 * math.pi / num_rays) * i
            true_ray_angle = true_th + rel_angle
            
            hit_dist, hit_occ = self.raycast_ground_truth(true_x, true_y, true_ray_angle, max_range)
            
            noisy_dist = hit_dist + self.sample_bounded_error(sns_p, sns_l, sns_u)
            noisy_dist = max(0.1, min(max_range, noisy_dist))
            
            perceived_angle = est_th + rel_angle + self.sample_bounded_error(rot_p, rot_l_rad, rot_u_rad)
            
            step_size = 0.2
            curr_dist = 0.0
            while curr_dist < noisy_dist:
                px = int(est_x + curr_dist * math.cos(perceived_angle))
                py = int(est_y + curr_dist * math.sin(perceived_angle))
                if 0 <= px < self.cols and 0 <= py < self.rows:
                    self.perceived_grid[py, px] = 1  
                    self.log_odds_map[py, px] = np.clip(self.log_odds_map[py, px] + L_FREE, -5.0, 5.0)
                curr_dist += step_size
                
            if hit_occ and noisy_dist < max_range:
                hx = int(est_x + noisy_dist * math.cos(perceived_angle))
                hy = int(est_y + noisy_dist * math.sin(perceived_angle))
                if 0 <= hx < self.cols and 0 <= hy < self.rows:
                    self.perceived_grid[hy, hx] = 2  
                    self.log_odds_map[hy, hx] = np.clip(self.log_odds_map[hy, hx] + L_OCC, -5.0, 5.0)

    def find_frontiers(self):
        frontiers = []
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in self.unreachable_frontiers:
                    continue
                prob = log_odds_to_prob(self.log_odds_map[r, c])
                if prob < 0.4:
                    has_unknown = False
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            n_prob = log_odds_to_prob(self.log_odds_map[nr, nc])
                            if 0.45 <= n_prob <= 0.55:
                                has_unknown = True
                                break
                    if has_unknown:
                        frontiers.append((r, c))
        return frontiers

    def get_frontier_metrics(self, cell):
        r, c = cell
        est_x, est_y, _ = self.est_pose
        a_cell = 0
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                n_prob = log_odds_to_prob(self.log_odds_map[nr, nc])
                if 0.45 <= n_prob <= 0.55:
                    a_cell += 1
        d_cell = max(0.1, math.hypot(c - est_x, r - est_y))
        return a_cell, d_cell, a_cell / d_cell

    def refresh_frontier_table(self):
        for item in self.score_table.get_children():
            self.score_table.delete(item)
            
        evaluated = []
        for f in self.find_frontiers():
            a_cell, d_cell, score = self.get_frontier_metrics(f)
            evaluated.append((f, a_cell, d_cell, score))
            
        evaluated.sort(key=lambda x: x[3], reverse=True)
        for rank, (cell, a_cell, d_cell, score) in enumerate(evaluated, start=1):
            self.score_table.insert("", tk.END, values=(
                f"#{rank}", f"({cell[0]},{cell[1]})", f"{a_cell}", f"{d_cell:.2f}", f"{score:.3f}"
            ))
        return evaluated

    def step_frontier(self):
        evaluated_frontiers = self.refresh_frontier_table()
        if not evaluated_frontiers:
            print("Exploration Complete!")
            return

        grid_prob = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                grid_prob[r, c] = log_odds_to_prob(self.log_odds_map[r, c])
                
        robot_grid = (int(self.est_pose[1]), int(self.est_pose[0]))
        valid_path = None
        selected_frontier = None
        
        for cell, a_cell, d_cell, score in evaluated_frontiers:
            path = astar_search(grid_prob, robot_grid, cell, self.rows, self.cols)
            if path and len(path) > 1:
                valid_path = path
                selected_frontier = cell
                break
            else:
                self.unreachable_frontiers.add(cell)

        if not valid_path:
            self.refresh_frontier_table()
            self.draw_all()
            return

        next_r, next_c = valid_path[1]
        target_x, target_y = next_c + 0.5, next_r + 0.5
        dx, dy = target_x - self.true_pose[0], target_y - self.true_pose[1]
        target_heading = math.atan2(dy, dx)
        
        step_len = min(0.8, math.hypot(dx, dy))
        new_true_x = self.true_pose[0] + step_len * math.cos(target_heading)
        new_true_y = self.true_pose[1] + step_len * math.sin(target_heading)
        
        if 0 <= int(new_true_x) < self.cols and 0 <= int(new_true_y) < self.rows:
            if self.ground_truth[int(new_true_y), int(new_true_x)] == 0:
                self.true_pose = [new_true_x, new_true_y, target_heading]
            else:
                self.unreachable_frontiers.add(selected_frontier)
                
        pos_p = self.pos_p_err_var.get()
        pos_l, pos_u = self.pos_lower_var.get(), self.pos_upper_var.get()

        rot_p = self.rot_p_err_var.get()
        rot_l_rad = math.radians(self.rot_lower_var.get())
        rot_u_rad = math.radians(self.rot_upper_var.get())
        
        self.est_pose = [
            self.true_pose[0] + self.sample_bounded_error(pos_p, pos_l, pos_u),
            self.true_pose[1] + self.sample_bounded_error(pos_p, pos_l, pos_u),
            self.true_pose[2] + self.sample_bounded_error(rot_p, rot_l_rad, rot_u_rad)
        ]
        
        self.update_mapping()
        self.update_error_metrics()
        self.refresh_frontier_table()
        self.draw_all()

    def auto_run(self):
        if self.find_frontiers():
            self.step_frontier()
            self.root.after(200, self.auto_run)

    def draw_all(self):
        self.draw_ground_truth()
        self.draw_errored_perception_grid()
        self.draw_belief_map()

    def draw_ground_truth(self):
        self.canvas_gt.delete("all")
        cw, ch = 280 // self.cols, 280 // self.rows
        for r in range(self.rows):
            for c in range(self.cols):
                color = "black" if self.ground_truth[r, c] == 1 else "white"
                self.canvas_gt.create_rectangle(c*cw, r*ch, (c+1)*cw, (r+1)*ch, fill=color, outline="#EEE")
                
        tx, ty, th = self.true_pose
        rx, ry = tx * cw, ty * ch
        self.canvas_gt.create_oval(rx-4, ry-4, rx+4, ry+4, fill="blue")
        self.canvas_gt.create_line(rx, ry, rx + 10*math.cos(th), ry + 10*math.sin(th), fill="red", width=2)

    def draw_errored_perception_grid(self):
        self.canvas_perc.delete("all")
        cw, ch = 280 // self.cols, 280 // self.rows
        
        for r in range(self.rows):
            for c in range(self.cols):
                state = self.perceived_grid[r, c]
                if state == 0:
                    color = "#E0E0E0"  # Unseen
                elif state == 1:
                    color = "#C8E6C9"  # Perceived Free
                elif state == 2:
                    color = "#E53935"  # Perceived Obstacle
                    
                self.canvas_perc.create_rectangle(c*cw, r*ch, (c+1)*cw, (r+1)*ch, fill=color, outline="#B0BEC5")

        ex, ey, eth = self.est_pose
        erx, ery = ex * cw, ey * ch
        self.canvas_perc.create_oval(erx-5, ery-5, erx+5, ery+5, fill="orange")
        self.canvas_perc.create_line(erx, ery, erx + 12*math.cos(eth), ery + 12*math.sin(eth), fill="purple", width=2)

    def draw_belief_map(self):
        self.canvas_belief.delete("all")
        cw, ch = 280 // self.cols, 280 // self.rows
        frontiers = set(self.find_frontiers())
        
        for r in range(self.rows):
            for c in range(self.cols):
                prob = log_odds_to_prob(self.log_odds_map[r, c])
                if (r, c) in frontiers:
                    color = "#FF9999"  # Active Candidate Frontier
                elif (r, c) in self.unreachable_frontiers:
                    color = "#FFD700"  # YELLOW BOX = Unreachable Frontier
                else:
                    gray = int((1.0 - prob) * 255)
                    color = f"#{gray:02x}{gray:02x}{gray:02x}"
                self.canvas_belief.create_rectangle(c*cw, r*ch, (c+1)*cw, (r+1)*ch, fill=color, outline="#EEE")

        ex, ey, eth = self.est_pose
        erx, ery = ex * cw, ey * ch
        self.canvas_belief.create_oval(erx-4, ery-4, erx+4, ery+4, fill="orange")
        self.canvas_belief.create_line(erx, ery, erx + 10*math.cos(eth), ery + 10*math.sin(eth), fill="purple", width=2)

if __name__ == "__main__":
    root = tk.Tk()
    app = LegendMultiPanelSim(root)
    root.mainloop()