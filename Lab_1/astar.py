# astar.py
import heapq
import math
import time

class AStarPlanner:
    def __init__(self, env):
        self.env = env

    def heuristic(self, a, b, mode="Auto (Manhattan)", manual_val=0.0):
        if mode == "Manual":
            return manual_val
        elif mode == "Auto (Euclidean)":
            return math.hypot(a[0] - b[0], a[1] - b[1])
        else:  # Manhattan
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def plan(self, current_start=None, current_goal=None, h_mode="Auto (Manhattan)", manual_h_val=0.0, track_costs=None):
        start_time = time.perf_counter()
        s = current_start if current_start else self.env.start
        g = current_goal if current_goal else self.env.goal

        # Optional cost dictionary tracking: default enabled only for small maps (<= 2500 cells)
        if track_costs is None:
            track_costs = (self.env.rows * self.env.cols <= 2500)

        g_score = {s: 0.0}
        f_score = {s: self.heuristic(s, g, h_mode, manual_h_val)}
        came_from = {}
        open_set = []
        heapq.heappush(open_set, (f_score[s], s))
        open_set_hash = {s}

        explored = set()
        h_score = {s: f_score[s]} if track_costs else {}

        while open_set:
            _, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current == g:
                end_time = time.perf_counter()
                path = self._reconstruct_path(came_from, current)
                time_ms = (end_time - start_time) * 1000
                return path, len(explored), time_ms, explored, (g_score if track_costs else {}), (h_score if track_costs else {}), (f_score if track_costs else {})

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

                    if track_costs:
                        h_score[neighbor] = h_val

                    if neighbor not in open_set_hash:
                        open_set_hash.add(neighbor)
                        heapq.heappush(open_set, (f_val, neighbor))

        end_time = time.perf_counter()
        time_ms = (end_time - start_time) * 1000
        return [], len(explored), time_ms, explored, (g_score if track_costs else {}), (h_score if track_costs else {}), (f_score if track_costs else {})

    def plan_generator(self, current_start=None, current_goal=None, h_mode="Auto (Manhattan)", manual_h_val=0.0, track_costs=None):
        start_time = time.perf_counter()
        s = current_start if current_start else self.env.start
        g = current_goal if current_goal else self.env.goal

        if track_costs is None:
            track_costs = (self.env.rows * self.env.cols <= 2500)

        g_score = {s: 0.0}
        f_score = {s: self.heuristic(s, g, h_mode, manual_h_val)}
        came_from = {}
        open_set = []
        heapq.heappush(open_set, (f_score[s], s))
        open_set_hash = {s}

        explored = set()
        h_score = {s: f_score[s]} if track_costs else {}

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
                    "g_score": g_score if track_costs else {},
                    "h_score": h_score if track_costs else {},
                    "f_score": f_score if track_costs else {},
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

                    if track_costs:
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
                "g_score": g_score if track_costs else {},
                "h_score": h_score if track_costs else {},
                "f_score": f_score if track_costs else {},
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
            "g_score": {},
            "h_score": {},
            "f_score": {},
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