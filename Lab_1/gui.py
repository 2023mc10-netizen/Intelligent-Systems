# gui.py
import gc
import tkinter as tk
from tkinter import ttk, messagebox

class PathfindingGUI:
    def __init__(self, root, env, astar_planner, dstarlite_planner):
        self.root = root
        self.root.title("High-Performance Pathfinding Visualizer (500x500 Optimized)")
        self.root.geometry("1080x760")

        self.env = env
        self.astar = astar_planner
        self.dstar = dstarlite_planner

        self.grid_rows_var = tk.StringVar(value=str(self.env.rows))
        self.grid_cols_var = tk.StringVar(value=str(self.env.cols))

        self.current_agent_pos = self.env.start
        self.current_path = []
        self.explored_cells = set()
        self.open_set_cells = set()
        self.currently_popped_node = None
        
        self.astar_g = {}
        self.astar_h = {}
        self.astar_f = {}

        self.selected_algorithm = tk.StringVar(value="A*")
        self.click_mode_var = tk.StringVar(value="Obstacle")
        self.show_costs_var = tk.BooleanVar(value=True)
        
        self.h_mode_var = tk.StringVar(value="Auto (Manhattan)")
        self.manual_h_entry_var = tk.StringVar(value="0.0")

        self.obs_percentage_var = tk.StringVar(value="15")
        self.move_count_var = tk.StringVar(value="3")

        self.cell_size = 35
        self.anim_gen = None
        self.is_animating = False
        self.anim_speed_ms = tk.IntVar(value=50)

        self._build_ui()
        self.draw_grid()

    def _build_ui(self):
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # LEFT FRAME: Canvas Viewport
        left_frame = ttk.Frame(main_pane)
        main_pane.add(left_frame, weight=3)

        self.canvas = tk.Canvas(left_frame, bg="#FAFAFA", highlightthickness=1, highlightbackground="#CFD8DC")
        self.h_scroll = ttk.Scrollbar(left_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.v_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.canvas.yview)

        self.canvas.configure(xscrollcommand=self.h_scroll.set, yscrollcommand=self.v_scroll.set)

        self.v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<Configure>", lambda e: self.draw_grid())

        self.canvas.bind_all("<MouseWheel>", self.on_mouse_wheel)
        self.canvas.bind_all("<Button-4>", self.on_mouse_wheel)
        self.canvas.bind_all("<Button-5>", self.on_mouse_wheel)

        # RIGHT FRAME: Control Panel
        control_frame = ttk.Frame(main_pane, padding=10, width=330)
        main_pane.add(control_frame, weight=1)

        ttk.Label(control_frame, text="Control Panel", font=("Helvetica", 13, "bold")).pack(pady=2)

        # Grid Scale Inputs
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Grid Scale (Rows x Cols):", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)

        grid_size_frame = ttk.Frame(control_frame)
        grid_size_frame.pack(fill=tk.X, pady=2)
        ttk.Label(grid_size_frame, text="Rows:").pack(side=tk.LEFT)
        ttk.Entry(grid_size_frame, textvariable=self.grid_rows_var, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Label(grid_size_frame, text="Cols:").pack(side=tk.LEFT, padx=(4, 0))
        ttk.Entry(grid_size_frame, textvariable=self.grid_cols_var, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Button(grid_size_frame, text="Resize Grid", command=self.apply_grid_size).pack(side=tk.RIGHT, padx=2)

        # Placement Mode
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Click Placement Mode:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        click_frame = ttk.Frame(control_frame)
        click_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(click_frame, text="Obstacle", variable=self.click_mode_var, value="Obstacle").pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(click_frame, text="Start 🟢", variable=self.click_mode_var, value="Start").pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(click_frame, text="Goal 🔴", variable=self.click_mode_var, value="Goal").pack(side=tk.LEFT, padx=2)

        # Algorithm Selection
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Algorithm:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        algo_frame = ttk.Frame(control_frame)
        algo_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(algo_frame, text="A*", variable=self.selected_algorithm, value="A*", command=self.on_algorithm_change).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(algo_frame, text="D* Lite", variable=self.selected_algorithm, value="D* Lite", command=self.on_algorithm_change).pack(side=tk.LEFT, padx=5)

        # Controls
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Search Animation Controls:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)

        anim_btn_frame = ttk.Frame(control_frame)
        anim_btn_frame.pack(fill=tk.X, pady=2)
        self.btn_animate = ttk.Button(anim_btn_frame, text="▶ Play", command=self.start_animation)
        self.btn_animate.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        self.btn_pause = ttk.Button(anim_btn_frame, text="⏸ Pause", command=self.pause_animation, state="disabled")
        self.btn_pause.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        self.btn_step = ttk.Button(anim_btn_frame, text="⏭ Step", command=self.single_step_animation)
        self.btn_step.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)

        speed_frame = ttk.Frame(control_frame)
        speed_frame.pack(fill=tk.X, pady=2)
        ttk.Label(speed_frame, text="Delay (ms):").pack(side=tk.LEFT)
        ttk.Scale(speed_frame, from_=5, to=300, variable=self.anim_speed_ms, orient="horizontal").pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)

        # Priority Queue Inspector (Capped Rendering)
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Priority Queue (Top 25):", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        queue_frame = ttk.Frame(control_frame)
        queue_frame.pack(fill=tk.BOTH, expand=True, pady=2)

        self.queue_listbox = tk.Listbox(queue_frame, height=5, font=("Consolas", 8), bg="#F8F9FA")
        scrollbar = ttk.Scrollbar(queue_frame, orient="vertical", command=self.queue_listbox.yview)
        self.queue_listbox.config(yscrollcommand=scrollbar.set)
        self.queue_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Obstacles Sampling
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Obstacles:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        obs_frame = ttk.Frame(control_frame)
        obs_frame.pack(fill=tk.X, pady=2)
        ttk.Label(obs_frame, text="Cov %:").pack(side=tk.LEFT)
        ttk.Entry(obs_frame, textvariable=self.obs_percentage_var, width=4).pack(side=tk.LEFT, padx=2)
        ttk.Button(obs_frame, text="Random Gen", command=self.generate_random_obstacles).pack(side=tk.LEFT, padx=2)
        ttk.Button(obs_frame, text="Shift", command=self.move_obstacles_randomly).pack(side=tk.RIGHT, padx=2)

        # Heuristic Modes
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        h_frame = ttk.Frame(control_frame)
        h_frame.pack(fill=tk.X, pady=2)
        cbo_h = ttk.Combobox(h_frame, textvariable=self.h_mode_var, values=["Auto (Manhattan)", "Auto (Euclidean)", "Manual"], state="readonly", width=15)
        cbo_h.pack(side=tk.LEFT)
        cbo_h.bind("<<ComboboxSelected>>", lambda e: self.clear_solution_visuals())

        # Options & Solver Actions
        ttk.Checkbutton(control_frame, text="Show Costs Overlay (Small Maps)", variable=self.show_costs_var, command=self.draw_grid).pack(anchor=tk.W, pady=2)
        btn_action_frame = ttk.Frame(control_frame)
        btn_action_frame.pack(fill=tk.X, pady=4)
        ttk.Button(btn_action_frame, text="Instant Solve", command=self.compute_path_instant).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_action_frame, text="Reset Grid", command=self.reset_all).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        # Metrics Panel
        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        self.lbl_time = ttk.Label(control_frame, text="Execution Time: -- ms", font=("Helvetica", 8))
        self.lbl_time.pack(anchor=tk.W)
        self.lbl_nodes = ttk.Label(control_frame, text="Cells Processed: --", font=("Helvetica", 8))
        self.lbl_nodes.pack(anchor=tk.W)
        self.lbl_path_len = ttk.Label(control_frame, text="Path Length: --", font=("Helvetica", 8))
        self.lbl_path_len.pack(anchor=tk.W)

    def on_mouse_wheel(self, event):
        if event.num == 4:
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(1, "units")
        elif hasattr(event, 'delta') and event.delta:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self.draw_grid()

    def apply_grid_size(self):
        try:
            r = int(self.grid_rows_var.get())
            c = int(self.grid_cols_var.get())
            if r < 3 or c < 3:
                messagebox.showwarning("Invalid Input", "Grid dimensions must be at least 3x3.")
                return
        except ValueError:
            messagebox.showwarning("Invalid Input", "Please enter valid integers.")
            return

        self.pause_animation()
        self.env.resize(r, c)
        self.current_agent_pos = self.env.start
        self.dstar.initialize()
        self.reset_all()

    def clear_solution_visuals(self):
        self.pause_animation()
        self.anim_gen = None
        self.current_path = []
        self.explored_cells.clear()
        self.open_set_cells.clear()
        self.currently_popped_node = None
        self.astar_g.clear()
        self.astar_h.clear()
        self.astar_f.clear()
        
        self.queue_listbox.delete(0, tk.END)
        self.queue_listbox.insert(tk.END, "--- Awaiting Search ---")
        gc.collect()
        self.draw_grid()

    def get_manual_h_val(self):
        try:
            return max(0.0, float(self.manual_h_entry_var.get()))
        except ValueError:
            return 0.0

    def start_animation(self):
        self.pause_animation()
        algo = self.selected_algorithm.get()
        h_mode = self.h_mode_var.get()
        manual_val = self.get_manual_h_val()

        if algo == "A*":
            self.anim_gen = self.astar.plan_generator(
                current_start=self.current_agent_pos,
                current_goal=self.env.goal,
                h_mode=h_mode,
                manual_h_val=manual_val
            )
        elif algo == "D* Lite":
            self.dstar.h_mode = h_mode
            self.dstar.manual_h_val = manual_val
            self.dstar.s_start = self.current_agent_pos
            self.dstar.s_goal = self.env.goal
            self.anim_gen = self.dstar.compute_shortest_path_generator()

        self.is_animating = True
        self.btn_animate.config(state="disabled")
        self.btn_pause.config(state="normal")
        self.run_animation_loop()

    def run_animation_loop(self):
        if not self.is_animating or self.anim_gen is None:
            return

        try:
            step = next(self.anim_gen)
            self.update_step_visualization(step)

            if step["done"]:
                self.is_animating = False
                self.btn_animate.config(state="normal")
                self.btn_pause.config(state="disabled")
            else:
                self.root.after(self.anim_speed_ms.get(), self.run_animation_loop)

        except StopIteration:
            self.is_animating = False
            self.btn_animate.config(state="normal")
            self.btn_pause.config(state="disabled")

    def pause_animation(self):
        self.is_animating = False
        self.btn_animate.config(state="normal")
        self.btn_pause.config(state="disabled")

    def single_step_animation(self):
        self.pause_animation()
        if self.anim_gen is None:
            algo = self.selected_algorithm.get()
            h_mode = self.h_mode_var.get()
            manual_val = self.get_manual_h_val()

            if algo == "A*":
                self.anim_gen = self.astar.plan_generator(
                    current_start=self.current_agent_pos,
                    current_goal=self.env.goal,
                    h_mode=h_mode,
                    manual_h_val=manual_val
                )
            elif algo == "D* Lite":
                self.dstar.h_mode = h_mode
                self.dstar.manual_h_val = manual_val
                self.dstar.s_start = self.current_agent_pos
                self.dstar.s_goal = self.env.goal
                self.anim_gen = self.dstar.compute_shortest_path_generator()

        try:
            step = next(self.anim_gen)
            self.update_step_visualization(step)
            if step["done"]:
                self.anim_gen = None
        except StopIteration:
            self.anim_gen = None

    def update_step_visualization(self, step):
        algo = self.selected_algorithm.get()
        
        self.currently_popped_node = step.get("current")
        self.open_set_cells = step.get("open_nodes", set())
        self.explored_cells = step.get("explored", set())

        if algo == "A*":
            self.astar_g = step.get("g_score", {})
            self.astar_h = step.get("h_score", {})
            self.astar_f = step.get("f_score", {})

        if step.get("done", False):
            if algo == "D* Lite":
                self.current_path = self.dstar.extract_path()
            else:
                self.current_path = step.get("path", [])

        self.queue_listbox.delete(0, tk.END)
        queue_items = step.get("queue", [])
        
        for idx, item in enumerate(queue_items[:25]):
            if algo == "A*":
                f_val, node = item
                formatted_str = f"#{idx+1:02d} | f={f_val:.1f} | Cell {node}"
            else:
                key, node = item
                k1, k2 = key
                formatted_str = f"#{idx+1:02d} | k=({k1:.1f},{k2:.1f}) | Cell {node}"
            self.queue_listbox.insert(tk.END, formatted_str)

        self.lbl_time.config(text=f"Time: {step.get('time_ms', 0):.2f} ms")
        self.lbl_nodes.config(text=f"Processed: {step.get('nodes_explored', 0)}")
        self.lbl_path_len.config(text=f"Path Length: {len(self.current_path)}")

        self.draw_grid()

    def compute_path_instant(self):
        self.pause_animation()
        self.anim_gen = None
        algo = self.selected_algorithm.get()
        h_mode = self.h_mode_var.get()
        manual_val = self.get_manual_h_val()

        if algo == "A*":
            path, nodes_count, time_ms, explored, g_map, h_map, f_map = self.astar.plan(
                current_start=self.current_agent_pos,
                current_goal=self.env.goal,
                h_mode=h_mode,
                manual_h_val=manual_val
            )
            self.current_path = path
            self.explored_cells = explored
            self.open_set_cells.clear()
            self.currently_popped_node = None
            self.astar_g = g_map
            self.astar_h = h_map
            self.astar_f = f_map
            
            self.lbl_time.config(text=f"Time: {time_ms:.2f} ms")
            self.lbl_nodes.config(text=f"Explored: {nodes_count}")
            self.lbl_path_len.config(text=f"Path Length: {len(path)}")

        elif algo == "D* Lite":
            self.dstar.h_mode = h_mode
            self.dstar.manual_h_val = manual_val
            self.dstar.s_start = self.current_agent_pos
            self.dstar.s_goal = self.env.goal
            
            nodes_count, time_ms = self.dstar.compute_shortest_path()
            path = self.dstar.extract_path()

            self.current_path = path
            self.explored_cells = set(self.dstar.g.keys())
            self.open_set_cells = set(self.dstar.U_map.keys())
            self.currently_popped_node = None

            self.lbl_time.config(text=f"Time: {time_ms:.2f} ms")
            self.lbl_nodes.config(text=f"Processed: {nodes_count}")
            self.lbl_path_len.config(text=f"Path Length: {len(path)}")

        self.draw_grid()

    def generate_random_obstacles(self):
        try:
            pct = float(self.obs_percentage_var.get())
            pct = max(0.0, min(80.0, pct))
        except ValueError:
            pct = 15.0

        if not self.env.generate_random_obstacles(pct, start=self.current_agent_pos):
            messagebox.showwarning("Warning", "Could not generate valid map at this density.")
        
        self.dstar.initialize()
        self.clear_solution_visuals()

    def move_obstacles_randomly(self):
        try:
            k = int(self.move_count_var.get())
            k = max(1, k)
        except ValueError:
            k = 3

        moved_pairs = self.env.move_random_obstacles(k, start=self.current_agent_pos)
        if moved_pairs and self.selected_algorithm.get() == "D* Lite":
            for old_pos, new_pos in moved_pairs:
                self.dstar.update_obstacle(old_pos)
                self.dstar.update_obstacle(new_pos)

        self.clear_solution_visuals()

    def on_canvas_click(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        col = int(canvas_x // self.cell_size)
        row = int(canvas_y // self.cell_size)
        node = (row, col)

        if self.env.in_bounds(node):
            mode = self.click_mode_var.get()
            if mode == "Obstacle":
                self.env.toggle_obstacle(node)
                if self.selected_algorithm.get() == "D* Lite":
                    self.dstar.update_obstacle(node)
            elif mode == "Start":
                if self.env.set_start(node):
                    self.current_agent_pos = node
                    self.dstar.initialize()
            elif mode == "Goal":
                if self.env.set_goal(node):
                    self.dstar.initialize()

            self.clear_solution_visuals()

    def on_algorithm_change(self):
        self.dstar.s_start = self.current_agent_pos
        self.dstar.s_goal = self.env.goal
        self.dstar.initialize()
        self.clear_solution_visuals()

    def draw_grid(self):
        self.canvas.delete("all")
        
        total_width = self.env.cols * self.cell_size
        total_height = self.env.rows * self.cell_size
        self.canvas.config(scrollregion=(0, 0, total_width, total_height))

        # Viewport Culling Calculation
        vx1 = self.canvas.canvasx(0)
        vy1 = self.canvas.canvasy(0)
        vx2 = vx1 + max(self.canvas.winfo_width(), 100)
        vy2 = vy1 + max(self.canvas.winfo_height(), 100)

        min_c = max(0, int(vx1 // self.cell_size))
        max_c = min(self.env.cols, int(vx2 // self.cell_size) + 2)
        min_r = max(0, int(vy1 // self.cell_size))
        max_r = min(self.env.rows, int(vy2 // self.cell_size) + 2)

        algo = self.selected_algorithm.get()
        total_cells = self.env.rows * self.env.cols
        allow_cost_text = self.show_costs_var.get() and (total_cells <= 2500)

        for r in range(min_r, max_r):
            for c in range(min_c, max_c):
                x1, y1 = c * self.cell_size, r * self.cell_size
                x2, y2 = x1 + self.cell_size, y1 + self.cell_size
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                node = (r, c)
                bg_color = "white"

                is_inconsistent = False
                if algo == "D* Lite":
                    g_val = self.dstar.get_g(node)
                    rhs_val = self.dstar.get_rhs(node)
                    if g_val != rhs_val and not self.env.is_obstacle(node):
                        is_inconsistent = True

                if node in self.explored_cells and node != self.env.start and node != self.env.goal:
                    bg_color = "#FFF59D"
                if node in self.open_set_cells:
                    bg_color = "#E0F7FA"
                if is_inconsistent:
                    bg_color = "#FFCDD2"
                if node in self.current_path:
                    bg_color = "#90CAF9"
                if node == self.currently_popped_node:
                    bg_color = "#E1BEE7"
                if self.env.is_obstacle(node):
                    bg_color = "#424242"
                if node == self.env.goal:
                    bg_color = "#EF5350"
                if node == self.current_agent_pos:
                    bg_color = "#66BB6A"

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=bg_color, outline="#CFD8DC", width=1)

                if self.cell_size >= 25 and total_cells <= 2500:
                    self.canvas.create_text(x1 + 10, y1 + 7, text=f"{r},{c}", fill="#78909C", font=("Helvetica", max(5, self.cell_size // 7), "bold"))

                if allow_cost_text and not self.env.is_obstacle(node) and self.cell_size >= 32:
                    if algo == "A*":
                        if node in self.explored_cells or node in self.open_set_cells or node in self.current_path:
                            g_val = self.astar_g.get(node, float('inf'))
                            h_val = self.astar_h.get(node, float('inf'))
                            f_val = self.astar_f.get(node, float('inf'))

                            g_str = "∞" if g_val == float('inf') else f"{int(g_val)}"
                            h_str = "∞" if h_val == float('inf') else f"{h_val:.1f}".rstrip('0').rstrip('.')
                            f_str = "∞" if f_val == float('inf') else f"{f_val:.1f}".rstrip('0').rstrip('.')

                            self.canvas.create_text(cx, cy - 4, text=f"g:{g_str} h:{h_str}", fill="#1B5E20", font=("Helvetica", 6, "bold"))
                            self.canvas.create_text(cx, cy + 7, text=f"f:{f_str}", fill="#4A148C", font=("Helvetica", 7, "bold"))

                    elif algo == "D* Lite":
                        g_val = self.dstar.get_g(node)
                        rhs_val = self.dstar.get_rhs(node)

                        g_str = "∞" if g_val == float('inf') else f"{int(g_val)}"
                        rhs_str = "∞" if rhs_val == float('inf') else f"{int(rhs_val)}"

                        self.canvas.create_text(cx, cy - 4, text=f"g:{g_str}", fill="#1B5E20", font=("Helvetica", 7, "bold"))
                        self.canvas.create_text(cx, cy + 7, text=f"rhs:{rhs_str}", fill="#B71C1C", font=("Helvetica", 7, "bold"))

    def reset_all(self):
        self.env.reset_obstacles()
        self.env.start = (0, 0)
        self.env.goal = (self.env.rows - 1, self.env.cols - 1)
        self.current_agent_pos = self.env.start
        self.dstar.initialize()
        self.clear_solution_visuals()