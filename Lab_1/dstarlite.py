# dstar_lite.py
import heapq
import math
import time

class DStarLitePlanner:
    def __init__(self, env):
        self.env = env
        self.s_start = env.start
        self.s_goal = env.goal
        self.k_m = 0.0
        self.h_mode = "Auto (Manhattan)"
        self.manual_h_val = 0.0

        self.g = {}
        self.rhs = {}
        self.U = []
        self.U_map = {}
        self.initialize()

    def heuristic(self, a, b):
        if self.h_mode == "Manual":
            return self.manual_h_val
        elif self.h_mode == "Auto (Euclidean)":
            return math.hypot(a[0] - b[0], a[1] - b[1])
        else:  # Manhattan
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
        h_val = self.heuristic(self.s_start, u)
        return (min_val + h_val + self.k_m, min_val)

    def initialize(self):
        self.s_start = self.env.start
        self.s_goal = self.env.goal
        self.k_m = 0.0
        self.g.clear()
        self.rhs.clear()
        self.U.clear()
        self.U_map.clear()

        self.rhs[self.s_goal] = 0.0
        init_key = self.calculate_key(self.s_goal)
        self.U_map[self.s_goal] = init_key
        heapq.heappush(self.U, (init_key, self.s_goal))

    def update_vertex(self, u):
        if u != self.s_goal:
            min_rhs = float('inf')
            for s_p in self.env.get_neighbors(u):
                if not self.env.is_obstacle(s_p):
                    cost = 1.0
                    min_rhs = min(min_rhs, self.get_g(s_p) + cost)
            if min_rhs == float('inf') and u in self.rhs:
                del self.rhs[u]
            elif min_rhs != float('inf'):
                self.rhs[u] = min_rhs

        if u in self.U_map:
            del self.U_map[u]

        if self.get_g(u) != self.get_rhs(u):
            key = self.calculate_key(u)
            self.U_map[u] = key
            heapq.heappush(self.U, (key, u))

    def compute_shortest_path(self, max_iterations=100000):
        start_time = time.perf_counter()
        nodes_processed = 0

        while self.U and max_iterations > 0:
            max_iterations -= 1
            
            while self.U:
                k_old, u = self.U[0]
                if u in self.U_map and self.U_map[u] == k_old:
                    break
                heapq.heappop(self.U)

            if not self.U:
                break

            top_key = self.U[0][0]
            start_key = self.calculate_key(self.s_start)
            rhs_start = self.get_rhs(self.s_start)
            g_start = self.get_g(self.s_start)

            if top_key >= start_key and rhs_start == g_start:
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
                self.g[u] = self.get_rhs(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)
            else:
                self.g[u] = float('inf')
                self.update_vertex(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)

        end_time = time.perf_counter()
        return nodes_processed, (end_time - start_time) * 1000

    def compute_shortest_path_generator(self, max_iterations=100000):
        start_time = time.perf_counter()
        nodes_processed = 0

        while self.U and max_iterations > 0:
            max_iterations -= 1

            while self.U:
                k_old, u = self.U[0]
                if u in self.U_map and self.U_map[u] == k_old:
                    break
                heapq.heappop(self.U)

            if not self.U:
                break

            top_key = self.U[0][0]
            start_key = self.calculate_key(self.s_start)
            rhs_start = self.get_rhs(self.s_start)
            g_start = self.get_g(self.s_start)

            if top_key >= start_key and rhs_start == g_start:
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
                self.g[u] = self.get_rhs(u)
                for s_p in self.env.get_neighbors(u):
                    if not self.env.is_obstacle(s_p):
                        self.update_vertex(s_p)
            else:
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
                "queue": sorted([(self.U_map[node], node) for node in list(self.U_map.keys())[:25]]),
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

    def update_obstacle(self, node):
        self.update_vertex(node)
        for nbr in self.env.get_neighbors(node):
            self.update_vertex(nbr)