import gc
import heapq
import math
import random
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox, ttk


class GridEnvironment:
    def __init__(self, rows=10, cols=10):
        self.resize(rows, cols)

    def resize(self, rows, cols):
        self.rows = max(3, rows)
        self.cols = max(3, cols)
        self.start = (0, 0)
        self.goal = (self.rows - 1, self.cols - 1)
        self.obstacles = set()

    def set_start(self, node):
        if self.in_bounds(node) and node != self.goal:
            self.start = node
            self.obstacles.discard(node)
            return True
        return False

    def set_goal(self, node):
        if self.in_bounds(node) and node != self.start:
            self.goal = node
            self.obstacles.discard(node)
            return True
        return False

    def in_bounds(self, node):
        r, c = node
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_obstacle(self, node):
        return node in self.obstacles

    def toggle_obstacle(self, node):
        if node == self.start or node == self.goal:
            return False
        if node in self.obstacles:
            self.obstacles.remove(node)
            return False
        else:
            self.obstacles.add(node)
            return True

    def get_neighbors(self, node):
        r, c = node
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [pt for pt in candidates if 0 <= pt[0] < self.rows and 0 <= pt[1] < self.cols]

    def reset_obstacles(self):
        self.obstacles.clear()

    def has_valid_path(self, start=None, goal=None):
        s = start if start is not None else self.start
        g = goal if goal is not None else self.goal

        if s in self.obstacles or g in self.obstacles:
            return False
        if s == g:
            return True

        queue = deque([s])
        visited = {s}

        while queue:
            curr = queue.popleft()
            if curr == g:
                return True
            for nxt in self.get_neighbors(curr):
                if nxt not in self.obstacles and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        return False

    def generate_random_obstacles(self, percentage, start=None, goal=None, max_attempts=30):
        s = start if start is not None else self.start
        g = goal if goal is not None else self.goal

        total_cells = self.rows * self.cols
        requested_count = int((percentage / 100.0) * (total_cells - 2))
        target_count = min(requested_count, int(total_cells * 0.70))

        buffer_zone = {s, g}
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                b1 = (s[0] + dr, s[1] + dc)
                b2 = (g[0] + dr, g[1] + dc)
                if self.in_bounds(b1):
                    buffer_zone.add(b1)
                if self.in_bounds(b2):
                    buffer_zone.add(b2)

        all_candidates = [
            (r, c) for r in range(self.rows) for c in range(self.cols)
            if (r, c) not in buffer_zone
        ]

        if len(all_candidates) < target_count:
            target_count = len(all_candidates)

        backup_obstacles = self.obstacles.copy()

        for attempt in range(max_attempts):
            curr_target = target_count
            if attempt > 15:
                curr_target = int(target_count * (1.0 - (attempt - 15) * 0.04))
                curr_target = max(0, curr_target)

            candidate_obstacles = set(random.sample(all_candidates, curr_target))
            self.obstacles = candidate_obstacles

            if self.has_valid_path(s, g):
                return True

        self.obstacles = backup_obstacles
        return False

    def move_random_obstacles(self, count, start=None, goal=None, max_attempts=20):
        s = start if start is not None else self.start
        g = goal if goal is not None else self.goal

        if not self.obstacles or count <= 0:
            return []

        actual_count = min(count, len(self.obstacles))
        to_move = random.sample(list(self.obstacles), actual_count)

        available_cells = [
            (r, c) for r in range(self.rows) for c in range(self.cols)
            if (r, c) != s and (r, c) != g and (r, c) not in self.obstacles
        ]

        if len(available_cells) < actual_count:
            return []

        backup_obstacles = self.obstacles.copy()

        for _ in range(max_attempts):
            new_positions = set(random.sample(available_cells, actual_count))
            trial_obstacles = self.obstacles.copy()
            moved_pairs = []

            for old_pos, new_pos in zip(to_move, new_positions):
                trial_obstacles.remove(old_pos)
                trial_obstacles.add(new_pos)
                moved_pairs.append((old_pos, new_pos))

            self.obstacles = trial_obstacles

            if self.has_valid_path(s, g):
                return moved_pairs

        self.obstacles = backup_obstacles
        return []


class DStarLitePlanner:
    def __init__(self, env):
        self.env = env
        self.s_start = env.start
        self.s_goal = env.goal
        self.s_last = env.start
        self.k_m = 0.0
        self.h_mode = "Auto (Manhattan)"
        self.manual_h_val = 0.0

        self.g = {}
        self.rhs = {}
        self.U = []
        self.U_map = {}
        self.expansion_count = {}
        self.initialize()

    def heuristic(self, a, b):
        if self.h_mode == "Manual":
            return self.manual_h_val
        elif self.h_mode == "Auto (Euclidean)":
            return math.hypot(a[0] - b[0], a[1] - b[1])
        else:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_g(self, u):
        return self.g.get(u, float('inf'))

    def get_rhs(self, u):
        if u == self.s_goal:
            return 0.0
        return self.rhs.get(u, float('inf'))

    def calculate_key(self, u):
        g_val = self.get_g(u)
        rhs_val = self.get_rhs(u)
        min_val = min(g_val, rhs_val)
        if min_val == float('inf'):
            return (float('inf'), float('inf'))
        h_val = self.heuristic(self.s_start, u)
        return (round(min_val + h_val + self.k_m, 5), round(min_val, 5))

    def top_key(self):
        while self.U:
            k, u = self.U[0]
            if u in self.U_map and self.U_map[u] == k:
                return k
            heapq.heappop(self.U)
        return (float('inf'), float('inf'))

    def initialize(self):
        self.s_start = self.env.start
        self.s_goal = self.env.goal
        self.s_last = self.env.start
        self.k_m = 0.0
        self.g.clear()
        self.rhs.clear()
        self.U.clear()
        self.U_map.clear()
        self.expansion_count.clear()

        self.rhs[self.s_goal] = 0.0
        init_key = self.calculate_key(self.s_goal)
        self.U_map[self.s_goal] = init_key
        heapq.heappush(self.U, (init_key, self.s_goal))

    def update_start(self, new_start):
        if new_start != self.s_start:
            self.k_m += self.heuristic(self.s_last, new_start)
            self.s_start = new_start
            self.s_last = new_start

    def update_vertex(self, u):
        if self.env.is_obstacle(u):
            self.rhs.pop(u, None)
            self.g.pop(u, None)
        elif u != self.s_goal:
            min_rhs = float('inf')
            for s_p in self.env.get_neighbors(u):
                if not self.env.is_obstacle(s_p):
                    nbr_g = self.get_g(s_p)
                    if nbr_g != float('inf'):
                        min_rhs = min(min_rhs, nbr_g + 1.0)

            if min_rhs == float('inf'):
                self.rhs.pop(u, None)
            else:
                self.rhs[u] = min_rhs

        if u in self.U_map:
            del self.U_map[u]

        g_val = self.get_g(u)
        rhs_val = self.get_rhs(u)

        if abs(g_val - rhs_val) > 1e-6:
            key = self.calculate_key(u)
            self.U_map[u] = key
            heapq.heappush(self.U, (key, u))

    def update_obstacle(self, node):
        if self.env.is_obstacle(node):
            self.g.pop(node, None)
            self.rhs.pop(node, None)
            if node in self.U_map:
                del self.U_map[node]
        else:
            self.update_vertex(node)

        for nbr in self.env.get_neighbors(node):
            self.update_vertex(nbr)

    def _get_top_queue_snapshot(self, limit=25):
        top_items = []
        for key, node in self.U:
            if node in self.U_map and self.U_map[node] == key:
                top_items.append((key, node))
                if len(top_items) >= limit * 2:
                    break
        top_items.sort(key=lambda x: x[0])
        return top_items[:limit]

    def compute_shortest_path(self, max_iterations=None):
        if max_iterations is None:
            max_iterations = max(200000, self.env.rows * self.env.cols * 2)

        start_time = time.perf_counter()
        nodes_processed = 0

        while max_iterations > 0:
            max_iterations -= 1

            t_key = self.top_key()
            start_key = self.calculate_key(self.s_start)
            rhs_start = self.get_rhs(self.s_start)
            g_start = self.get_g(self.s_start)

            if t_key >= start_key and abs(rhs_start - g_start) <= 1e-6:
                break

            if not self.U:
                break

            k_old, u = heapq.heappop(self.U)
            if u not in self.U_map or self.U_map[u] != k_old:
                continue

            del self.U_map[u]
            nodes_processed += 1
            k_new = self.calculate_key(u)

            if k_old < k_new:
                self.U_map[u] = k_new
                heapq.heappush(self.U, (k_new, u))
            elif self.get_g(u) > self.get_rhs(u):
                self.expansion_count[u] = self.expansion_count.get(u, 0) + 1
                self.g[u] = self.get_rhs(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)
            else:
                self.expansion_count[u] = self.expansion_count.get(u, 0) + 1
                self.g[u] = float('inf')
                self.update_vertex(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)

        end_time = time.perf_counter()
        return nodes_processed, (end_time - start_time) * 1000

    def compute_shortest_path_generator(self, max_iterations=None):
        if max_iterations is None:
            max_iterations = max(200000, self.env.rows * self.env.cols * 2)

        start_time = time.perf_counter()
        nodes_processed = 0

        while max_iterations > 0:
            max_iterations -= 1

            t_key = self.top_key()
            start_key = self.calculate_key(self.s_start)
            rhs_start = self.get_rhs(self.s_start)
            g_start = self.get_g(self.s_start)

            if t_key >= start_key and abs(rhs_start - g_start) <= 1e-6:
                break

            if not self.U:
                break

            k_old, u = heapq.heappop(self.U)
            if u not in self.U_map or self.U_map[u] != k_old:
                continue

            del self.U_map[u]
            nodes_processed += 1
            k_new = self.calculate_key(u)

            if k_old < k_new:
                self.U_map[u] = k_new
                heapq.heappush(self.U, (k_new, u))
            elif self.get_g(u) > self.get_rhs(u):
                self.expansion_count[u] = self.expansion_count.get(u, 0) + 1
                self.g[u] = self.get_rhs(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)
            else:
                self.expansion_count[u] = self.expansion_count.get(u, 0) + 1
                self.g[u] = float('inf')
                self.update_vertex(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)

            end_time = time.perf_counter()
            yield {
                "current": u,
                "open_nodes": set(self.U_map.keys()),
                "explored": set(self.g.keys()),
                "queue": self._get_top_queue_snapshot(25),
                "done": False,
                "time_ms": (end_time - start_time) * 1000,
                "nodes_explored": nodes_processed
            }

        end_time = time.perf_counter()
        yield {
            "current": None,
            "open_nodes": set(self.U_map.keys()),
            "explored": set(self.g.keys()),
            "queue": [],
            "done": True,
            "time_ms": (end_time - start_time) * 1000,
            "nodes_explored": nodes_processed
        }

    def extract_path(self):
        curr = self.s_start
        path = [curr]
        max_steps = self.env.rows * self.env.cols

        while curr != self.s_goal and max_steps > 0:
            max_steps -= 1
            best_nbr = None
            best_cost = float('inf')

            for nbr in self.env.get_neighbors(curr):
                if not self.env.is_obstacle(nbr):
                    cost = 1.0 + self.get_g(nbr)
                    if cost < best_cost:
                        best_cost = cost
                        best_nbr = nbr

            if best_nbr is None or best_cost == float('inf'):
                return []

            curr = best_nbr
            path.append(curr)

        return path if curr == self.s_goal else []


class AStarPlanner:
    def __init__(self, env):
        self.env = env

    def heuristic(self, a, b, mode="Auto (Manhattan)", manual_val=0.0):
        if mode == "Manual":
            return manual_val
        elif mode == "Auto (Euclidean)":
            return math.hypot(a[0] - b[0], a[1] - b[1])
        else:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def plan(self, current_start=None, current_goal=None, h_mode="Auto (Manhattan)", manual_h_val=0.0):
        start_time = time.perf_counter()
        s = current_start if current_start is not None else self.env.start
        g = current_goal if current_goal is not None else self.env.goal

        g_score = {s: 0.0}
        f_score = {s: self.heuristic(s, g, h_mode, manual_h_val)}
        came_from = {}
        open_set = []
        heapq.heappush(open_set, (f_score[s], s))
        open_set_hash = {s}

        explored = set()
        h_score = {s: f_score[s]}

        while open_set:
            _, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current == g:
                end_time = time.perf_counter()
                path = self._reconstruct_path(came_from, current)
                time_ms = (end_time - start_time) * 1000
                return path, len(explored), time_ms, explored, g_score, h_score, f_score

            explored.add(current)

            for neighbor in self.env.get_neighbors(current):
                if self.env.is_obstacle(neighbor):
                    continue

                tentative_g = g_score[current] + 1.0

                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h_val = self.heuristic(neighbor, g, h_mode, manual_h_val)
                    f_val = tentative_g + h_val
                    f_score[neighbor] = f_val
                    h_score[neighbor] = h_val

                    if neighbor not in open_set_hash:
                        open_set_hash.add(neighbor)
                        heapq.heappush(open_set, (f_val, neighbor))

        end_time = time.perf_counter()
        time_ms = (end_time - start_time) * 1000
        return [], len(explored), time_ms, explored, g_score, h_score, f_score

    def plan_generator(self, current_start=None, current_goal=None, h_mode="Auto (Manhattan)", manual_h_val=0.0):
        start_time = time.perf_counter()
        s = current_start if current_start is not None else self.env.start
        g = current_goal if current_goal is not None else self.env.goal

        g_score = {s: 0.0}
        f_score = {s: self.heuristic(s, g, h_mode, manual_h_val)}
        came_from = {}
        open_set = []
        heapq.heappush(open_set, (f_score[s], s))
        open_set_hash = {s}

        explored = set()
        h_score = {s: f_score[s]}

        while open_set:
            _, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current == g:
                end_time = time.perf_counter()
                path = self._reconstruct_path(came_from, current)
                yield {
                    "current": current,
                    "open_nodes": set(open_set_hash),
                    "explored": explored,
                    "queue": sorted(open_set)[:25],
                    "g_score": g_score,
                    "h_score": h_score,
                    "f_score": f_score,
                    "done": True,
                    "path": path,
                    "time_ms": (end_time - start_time) * 1000,
                    "nodes_explored": len(explored)
                }
                return

            explored.add(current)

            for neighbor in self.env.get_neighbors(current):
                if self.env.is_obstacle(neighbor):
                    continue

                tentative_g = g_score[current] + 1.0

                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h_val = self.heuristic(neighbor, g, h_mode, manual_h_val)
                    f_val = tentative_g + h_val
                    f_score[neighbor] = f_val
                    h_score[neighbor] = h_val

                    if neighbor not in open_set_hash:
                        open_set_hash.add(neighbor)
                        heapq.heappush(open_set, (f_val, neighbor))

            end_time = time.perf_counter()
            yield {
                "current": current,
                "open_nodes": set(open_set_hash),
                "explored": explored,
                "queue": sorted(open_set)[:25],
                "g_score": g_score,
                "h_score": h_score,
                "f_score": f_score,
                "done": False,
                "path": [],
                "time_ms": (end_time - start_time) * 1000,
                "nodes_explored": len(explored)
            }

        end_time = time.perf_counter()
        yield {
            "current": None,
            "open_nodes": set(),
            "explored": explored,
            "queue": [],
            "g_score": g_score,
            "h_score": h_score,
            "f_score": f_score,
            "done": True,
            "path": [],
            "time_ms": (end_time - start_time) * 1000,
            "nodes_explored": len(explored)
        }

    def _reconstruct_path(self, came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path


class PathfindingGUI:
    def __init__(self, root, env, astar_planner, dstarlite_planner):
        self.root = root
        self.root.title("Pathfinding Visualizer (A* & D* Lite)")

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        init_w = min(1160, max(780, screen_w - 80))
        init_h = min(780, max(560, screen_h - 80))
        self.root.geometry(f"{init_w}x{init_h}")
        self.root.minsize(680, 460)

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

        self.active_drag_mode = None
        self.drag_visited = set()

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
        self._last_canvas_size = (0, 0)

        self._build_ui()
        self.draw_grid()

    def _build_ui(self):
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Left pane: scrollable grid canvas
        left_frame = ttk.Frame(main_pane)
        main_pane.add(left_frame, weight=3)

        self.canvas = tk.Canvas(
            left_frame,
            bg="#FAFAFA",
            highlightthickness=1,
            highlightbackground="#CFD8DC",
            cursor="crosshair"
        )
        self.h_scroll = ttk.Scrollbar(left_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.v_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.canvas.yview)

        self.canvas.configure(xscrollcommand=self.h_scroll.set, yscrollcommand=self.v_scroll.set)

        self.v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_release)

        self.canvas.bind("<MouseWheel>", self.on_canvas_wheel)
        self.canvas.bind("<Control-MouseWheel>", self.on_ctrl_mouse_wheel)
        self.canvas.bind("<Button-4>", self.on_canvas_wheel)
        self.canvas.bind("<Button-5>", self.on_canvas_wheel)
        self.canvas.bind("<Control-Button-4>", lambda e: self.zoom(1.2))
        self.canvas.bind("<Control-Button-5>", lambda e: self.zoom(1 / 1.2))
        self.canvas.bind("<Configure>", self.on_canvas_configure)

        # Right pane: scrollable control panel
        right_outer = ttk.Frame(main_pane, width=360)
        main_pane.add(right_outer, weight=1)

        self.panel_canvas = tk.Canvas(right_outer, highlightthickness=0)
        self.panel_scroll = ttk.Scrollbar(right_outer, orient=tk.VERTICAL, command=self.panel_canvas.yview)
        self.panel_canvas.configure(yscrollcommand=self.panel_scroll.set)

        self.panel_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.panel_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        control_frame = ttk.Frame(self.panel_canvas, padding=10)
        self.panel_window = self.panel_canvas.create_window((0, 0), window=control_frame, anchor="nw")

        control_frame.bind("<Configure>", self._on_panel_frame_configure)
        self.panel_canvas.bind("<Configure>", self._on_panel_canvas_configure)

        self.panel_canvas.bind("<Enter>", lambda e: self._bind_panel_wheel(True))
        self.panel_canvas.bind("<Leave>", lambda e: self._bind_panel_wheel(False))
        control_frame.bind("<Enter>", lambda e: self._bind_panel_wheel(True))

        ttk.Label(control_frame, text="Control Panel", font=("Helvetica", 13, "bold")).pack(pady=2)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Grid Scale & Zoom:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)

        grid_size_frame = ttk.Frame(control_frame)
        grid_size_frame.pack(fill=tk.X, pady=2)
        ttk.Label(grid_size_frame, text="Rows:").pack(side=tk.LEFT)
        ttk.Entry(grid_size_frame, textvariable=self.grid_rows_var, width=4).pack(side=tk.LEFT, padx=1)
        ttk.Label(grid_size_frame, text="Cols:").pack(side=tk.LEFT, padx=(2, 0))
        ttk.Entry(grid_size_frame, textvariable=self.grid_cols_var, width=4).pack(side=tk.LEFT, padx=1)
        ttk.Button(grid_size_frame, text="Apply", command=self.apply_grid_size, width=6).pack(side=tk.RIGHT, padx=1)

        zoom_btn_frame = ttk.Frame(control_frame)
        zoom_btn_frame.pack(fill=tk.X, pady=2)
        ttk.Button(zoom_btn_frame, text="Zoom In (+)", command=lambda: self.zoom(1.25)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(zoom_btn_frame, text="Zoom Out (-)", command=lambda: self.zoom(0.8)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Click Placement Mode:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        click_frame = ttk.Frame(control_frame)
        click_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(click_frame, text="Obstacle", variable=self.click_mode_var, value="Obstacle").pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(click_frame, text="Start", variable=self.click_mode_var, value="Start").pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(click_frame, text="Goal", variable=self.click_mode_var, value="Goal").pack(side=tk.LEFT, padx=2)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Algorithm:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        algo_frame = ttk.Frame(control_frame)
        algo_frame.pack(fill=tk.X, pady=2)
        ttk.Radiobutton(algo_frame, text="A*", variable=self.selected_algorithm, value="A*", command=self.on_algorithm_change).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(algo_frame, text="D* Lite", variable=self.selected_algorithm, value="D* Lite", command=self.on_algorithm_change).pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Search Animation Controls:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)

        anim_btn_frame = ttk.Frame(control_frame)
        anim_btn_frame.pack(fill=tk.X, pady=2)
        self.btn_animate = ttk.Button(anim_btn_frame, text="Play", command=self.start_animation)
        self.btn_animate.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        self.btn_pause = ttk.Button(anim_btn_frame, text="Pause", command=self.pause_animation, state="disabled")
        self.btn_pause.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)
        self.btn_step = ttk.Button(anim_btn_frame, text="Step", command=self.single_step_animation)
        self.btn_step.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)

        speed_frame = ttk.Frame(control_frame)
        speed_frame.pack(fill=tk.X, pady=2)
        ttk.Label(speed_frame, text="Delay (ms):").pack(side=tk.LEFT)
        ttk.Scale(speed_frame, from_=5, to=300, variable=self.anim_speed_ms, orient="horizontal").pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Priority Queue (Top 25):", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        queue_frame = ttk.Frame(control_frame)
        queue_frame.pack(fill=tk.BOTH, expand=True, pady=2)

        self.queue_listbox = tk.Listbox(queue_frame, height=6, font=("Consolas", 8), bg="#F8F9FA")
        scrollbar = ttk.Scrollbar(queue_frame, orient="vertical", command=self.queue_listbox.yview)
        self.queue_listbox.config(yscrollcommand=scrollbar.set)
        self.queue_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Obstacles:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        obs_frame = ttk.Frame(control_frame)
        obs_frame.pack(fill=tk.X, pady=2)
        ttk.Label(obs_frame, text="Cov %:").pack(side=tk.LEFT)
        ttk.Entry(obs_frame, textvariable=self.obs_percentage_var, width=4).pack(side=tk.LEFT, padx=2)
        ttk.Button(obs_frame, text="Random Gen", command=self.generate_random_obstacles).pack(side=tk.LEFT, padx=2)
        ttk.Button(obs_frame, text="Shift", command=self.move_obstacles_randomly).pack(side=tk.RIGHT, padx=2)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(control_frame, text="Heuristic Mode:", font=("Helvetica", 9, "bold")).pack(anchor=tk.W)
        h_frame = ttk.Frame(control_frame)
        h_frame.pack(fill=tk.X, pady=2)
        cbo_h = ttk.Combobox(h_frame, textvariable=self.h_mode_var, values=["Auto (Manhattan)", "Auto (Euclidean)", "Manual"], state="readonly", width=16)
        cbo_h.pack(side=tk.LEFT)
        cbo_h.bind("<<ComboboxSelected>>", lambda e: self.on_heuristic_change())

        manual_val_frame = ttk.Frame(control_frame)
        manual_val_frame.pack(fill=tk.X, pady=2)
        ttk.Label(manual_val_frame, text="Manual H Value:").pack(side=tk.LEFT)
        ttk.Entry(manual_val_frame, textvariable=self.manual_h_entry_var, width=6).pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        ttk.Checkbutton(control_frame, text="Show Costs Overlay (F, G, H, RHS)", variable=self.show_costs_var, command=self.draw_grid).pack(anchor=tk.W, pady=2)
        btn_action_frame = ttk.Frame(control_frame)
        btn_action_frame.pack(fill=tk.X, pady=4)
        ttk.Button(btn_action_frame, text="Instant Solve", command=self.compute_path_instant).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(btn_action_frame, text="Reset Grid", command=self.reset_all).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        ttk.Separator(control_frame, orient="horizontal").pack(fill="x", pady=4)
        self.lbl_time = ttk.Label(control_frame, text="Execution Time: -- ms", font=("Helvetica", 8, "bold"))
        self.lbl_time.pack(anchor=tk.W)
        self.lbl_nodes = ttk.Label(control_frame, text="Cells Processed: --", font=("Helvetica", 8))
        self.lbl_nodes.pack(anchor=tk.W)
        self.lbl_path_len = ttk.Label(control_frame, text="Path Length: --", font=("Helvetica", 8))
        self.lbl_path_len.pack(anchor=tk.W)

    def _on_panel_frame_configure(self, event):
        self.panel_canvas.configure(scrollregion=self.panel_canvas.bbox("all"))

    def _on_panel_canvas_configure(self, event):
        self.panel_canvas.itemconfig(self.panel_window, width=event.width)

    def _bind_panel_wheel(self, enable):
        if enable:
            self.root.bind_all("<MouseWheel>", self._on_panel_wheel)
            self.root.bind_all("<Button-4>", self._on_panel_wheel)
            self.root.bind_all("<Button-5>", self._on_panel_wheel)
        else:
            self.root.unbind_all("<MouseWheel>")
            self.root.unbind_all("<Button-4>")
            self.root.unbind_all("<Button-5>")

    def _on_panel_wheel(self, event):
        if event.num == 4:
            self.panel_canvas.yview_scroll(-2, "units")
        elif event.num == 5:
            self.panel_canvas.yview_scroll(2, "units")
        elif hasattr(event, "delta") and event.delta:
            self.panel_canvas.yview_scroll(int(-1 * (event.delta / 120)) * 2, "units")

    def on_canvas_configure(self, event):
        size = (event.width, event.height)
        if size != self._last_canvas_size:
            self._last_canvas_size = size
            self.draw_grid()

    def zoom(self, factor):
        new_size = int(self.cell_size * factor)
        new_size = max(6, min(140, new_size))
        if new_size != self.cell_size:
            self.cell_size = new_size
            self.draw_grid()

    def on_ctrl_mouse_wheel(self, event):
        if event.delta > 0:
            self.zoom(1.2)
        elif event.delta < 0:
            self.zoom(1 / 1.2)

    def on_canvas_wheel(self, event):
        if event.num == 4:
            self.canvas.yview_scroll(-2, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(2, "units")
        elif hasattr(event, 'delta') and event.delta:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)) * 2, "units")
        return "break"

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
        self.cell_size = max(6, min(40, 700 // max(r, c)))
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

    def on_heuristic_change(self):
        self.dstar.h_mode = self.h_mode_var.get()
        self.dstar.manual_h_val = self.get_manual_h_val()
        self.dstar.initialize()
        self.clear_solution_visuals()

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
            self.dstar.update_start(self.current_agent_pos)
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
                self.dstar.update_start(self.current_agent_pos)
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
            self.dstar.update_start(self.current_agent_pos)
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
            messagebox.showwarning("Warning", "Could not generate valid obstacle layout at this density.")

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
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)

        col = int(cx // self.cell_size)
        row = int(cy // self.cell_size)
        node = (row, col)

        if not self.env.in_bounds(node):
            return

        self.drag_visited.clear()
        self.drag_visited.add(node)

        if node == self.current_agent_pos:
            self.active_drag_mode = "move_start"
            return
        elif node == self.env.goal:
            self.active_drag_mode = "move_goal"
            return

        mode = self.click_mode_var.get()
        if mode == "Start":
            if self.env.set_start(node):
                self.current_agent_pos = node
                self.dstar.update_start(node)
                self.clear_solution_visuals()
        elif mode == "Goal":
            if self.env.set_goal(node):
                self.dstar.s_goal = node
                self.dstar.initialize()
                self.clear_solution_visuals()
        elif mode == "Obstacle":
            is_now_obs = self.env.toggle_obstacle(node)
            self.active_drag_mode = "add_obs" if is_now_obs else "remove_obs"
            if self.selected_algorithm.get() == "D* Lite":
                self.dstar.update_obstacle(node)
            self.clear_solution_visuals()

    def on_canvas_drag(self, event):
        if self.active_drag_mode is None:
            return

        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)

        col = int(cx // self.cell_size)
        row = int(cy // self.cell_size)
        node = (row, col)

        if not self.env.in_bounds(node) or node in self.drag_visited:
            return

        self.drag_visited.add(node)

        if self.active_drag_mode == "move_start":
            if self.env.set_start(node):
                self.current_agent_pos = node
                self.dstar.update_start(node)
                self.clear_solution_visuals()
        elif self.active_drag_mode == "move_goal":
            if self.env.set_goal(node):
                self.dstar.s_goal = node
                self.dstar.initialize()
                self.clear_solution_visuals()
        elif self.active_drag_mode == "add_obs":
            if node != self.current_agent_pos and node != self.env.goal:
                if not self.env.is_obstacle(node):
                    self.env.obstacles.add(node)
                    if self.selected_algorithm.get() == "D* Lite":
                        self.dstar.update_obstacle(node)
                    self.clear_solution_visuals()
        elif self.active_drag_mode == "remove_obs":
            if self.env.is_obstacle(node):
                self.env.obstacles.remove(node)
                if self.selected_algorithm.get() == "D* Lite":
                    self.dstar.update_obstacle(node)
                self.clear_solution_visuals()

    def on_mouse_release(self, event):
        self.active_drag_mode = None
        self.drag_visited.clear()

    def on_algorithm_change(self):
        self.dstar.update_start(self.current_agent_pos)
        self.dstar.s_goal = self.env.goal
        self.clear_solution_visuals()

    def draw_grid(self):
        self.canvas.delete("all")

        total_width = self.env.cols * self.cell_size
        total_height = self.env.rows * self.cell_size
        self.canvas.config(scrollregion=(0, 0, total_width, total_height))

        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())

        x0 = self.canvas.canvasx(0)
        y0 = self.canvas.canvasy(0)
        x1 = self.canvas.canvasx(canvas_w)
        y1 = self.canvas.canvasy(canvas_h)

        min_col = max(0, int(x0 // self.cell_size))
        max_col = min(self.env.cols, int(x1 // self.cell_size) + 2)
        min_row = max(0, int(y0 // self.cell_size))
        max_row = min(self.env.rows, int(y1 // self.cell_size) + 2)

        algo = self.selected_algorithm.get()
        allow_cost_text = self.show_costs_var.get() and (self.cell_size >= 24)

        for r in range(min_row, max_row):
            for c in range(min_col, max_col):
                x1_c, y1_c = c * self.cell_size, r * self.cell_size
                x2_c, y2_c = x1_c + self.cell_size, y1_c + self.cell_size
                cx, cy = (x1_c + x2_c) / 2, (y1_c + y2_c) / 2

                node = (r, c)
                bg_color = "white"

                is_inconsistent = False
                if algo == "D* Lite":
                    g_val = self.dstar.get_g(node)
                    rhs_val = self.dstar.get_rhs(node)
                    if abs(g_val - rhs_val) > 1e-6 and not self.env.is_obstacle(node):
                        is_inconsistent = True

                if algo == "A*":
                    if node in self.explored_cells and node != self.env.start and node != self.env.goal:
                        bg_color = "#FFF59D"
                else:
                    exp_c = self.dstar.expansion_count.get(node, 0)
                    if exp_c == 1:
                        bg_color = "#FFF59D"
                    elif exp_c >= 2:
                        bg_color = "#FFB74D"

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

                self.canvas.create_rectangle(x1_c, y1_c, x2_c, y2_c, fill=bg_color, outline="#CFD8DC", width=1)

                if self.cell_size >= 28:
                    if node == self.current_agent_pos:
                        self.canvas.create_text(cx, cy - 6 if allow_cost_text else cy, text="S", fill="#1B5E20", font=("Helvetica", max(8, self.cell_size // 4), "bold"))
                    elif node == self.env.goal:
                        self.canvas.create_text(cx, cy - 6 if allow_cost_text else cy, text="G", fill="#B71C1C", font=("Helvetica", max(8, self.cell_size // 4), "bold"))
                    else:
                        self.canvas.create_text(x1_c + 10, y1_c + 7, text=f"{r},{c}", fill="#78909C", font=("Helvetica", max(5, self.cell_size // 8), "bold"))

                if allow_cost_text and not self.env.is_obstacle(node):
                    if algo == "A*":
                        if node in self.explored_cells or node in self.open_set_cells or node in self.current_path:
                            g_val = self.astar_g.get(node, float('inf'))
                            h_val = self.astar_h.get(node, float('inf'))
                            f_val = self.astar_f.get(node, float('inf'))

                            g_str = "∞" if g_val == float('inf') else f"{g_val:.1f}".rstrip('0').rstrip('.')
                            h_str = "∞" if h_val == float('inf') else f"{h_val:.1f}".rstrip('0').rstrip('.')
                            f_str = "∞" if f_val == float('inf') else f"{f_val:.1f}".rstrip('0').rstrip('.')

                            self.canvas.create_text(cx, cy - 6, text=f"F:{f_str}", fill="#4A148C", font=("Helvetica", max(6, self.cell_size // 5), "bold"))
                            self.canvas.create_text(cx, cy + 6, text=f"G:{g_str} H:{h_str}", fill="#1B5E20", font=("Helvetica", max(5, self.cell_size // 6), "bold"))

                    elif algo == "D* Lite":
                        g_val = self.dstar.get_g(node)
                        rhs_val = self.dstar.get_rhs(node)
                        h_val = self.dstar.heuristic(self.current_agent_pos, node)
                        min_val = min(g_val, rhs_val)
                        f_val = float('inf') if min_val == float('inf') else min_val + h_val

                        g_str = "∞" if g_val == float('inf') else f"{g_val:.1f}".rstrip('0').rstrip('.')
                        rhs_str = "∞" if rhs_val == float('inf') else f"{rhs_val:.1f}".rstrip('0').rstrip('.')
                        h_str = "∞" if h_val == float('inf') else f"{h_val:.1f}".rstrip('0').rstrip('.')
                        f_str = "∞" if f_val == float('inf') else f"{f_val:.1f}".rstrip('0').rstrip('.')

                        self.canvas.create_text(cx, cy - 6, text=f"F:{f_str} R:{rhs_str}", fill="#B71C1C", font=("Helvetica", max(5, self.cell_size // 6), "bold"))
                        self.canvas.create_text(cx, cy + 6, text=f"G:{g_str} H:{h_str}", fill="#1B5E20", font=("Helvetica", max(5, self.cell_size // 6), "bold"))

        if len(self.current_path) > 1:
            line_coords = []
            for (r, c) in self.current_path:
                cx = c * self.cell_size + self.cell_size / 2
                cy = r * self.cell_size + self.cell_size / 2
                line_coords.extend([cx, cy])
            self.canvas.create_line(*line_coords, fill="#1565C0", width=max(3, self.cell_size // 6), capstyle=tk.ROUND, joinstyle=tk.ROUND)

    def reset_all(self):
        self.env.reset_obstacles()
        self.env.start = (0, 0)
        self.env.goal = (self.env.rows - 1, self.env.cols - 1)
        self.current_agent_pos = self.env.start
        self.dstar.s_start = self.current_agent_pos
        self.dstar.s_goal = self.env.goal
        self.dstar.initialize()
        self.clear_solution_visuals()


if __name__ == "__main__":
    root = tk.Tk()
    env = GridEnvironment(rows=20, cols=20)
    astar_planner = AStarPlanner(env)
    dstar_planner = DStarLitePlanner(env)
    app = PathfindingGUI(root, env, astar_planner, dstar_planner)
    root.mainloop()
