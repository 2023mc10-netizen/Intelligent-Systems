# grid_env.py
import random
from collections import deque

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

    def has_valid_path(self, start=None, goal=None, max_visited=15000):
        """Bounded BFS search to keep RAM usage minimal."""
        s = start if start else self.start
        g = goal if goal else self.goal
        
        if s in self.obstacles or g in self.obstacles:
            return False

        queue = deque([s])
        visited = {s}

        while queue and len(visited) < max_visited:
            curr = queue.popleft()
            if curr == g:
                return True
            for nxt in self.get_neighbors(curr):
                if nxt not in self.obstacles and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        return len(visited) >= max_visited or False

    def generate_random_obstacles(self, percentage, start=None, goal=None, max_attempts=10):
        s = start if start else self.start
        g = goal if goal else self.goal

        total_cells = self.rows * self.cols
        requested_count = int((percentage / 100.0) * (total_cells - 2))
        target_count = min(requested_count, 20000) if total_cells > 100000 else requested_count

        buffer_zone = {s, g}
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                buffer_zone.add((s[0] + dr, s[1] + dc))
                buffer_zone.add((g[0] + dr, g[1] + dc))

        for _ in range(max_attempts):
            candidate_obstacles = set()
            while len(candidate_obstacles) < target_count:
                r = random.randint(0, self.rows - 1)
                c = random.randint(0, self.cols - 1)
                pt = (r, c)
                if pt not in buffer_zone:
                    candidate_obstacles.add(pt)

            old_obstacles = self.obstacles
            self.obstacles = candidate_obstacles

            if total_cells > 100000 or self.has_valid_path(s, g):
                return True
            
            self.obstacles = old_obstacles

        return False

    def move_random_obstacles(self, count, start=None, goal=None, max_attempts=15):
        s = start if start else self.start
        g = goal if goal else self.goal

        if not self.obstacles or count <= 0:
            return []

        actual_count = min(count, len(self.obstacles))
        to_move = random.sample(list(self.obstacles), actual_count)

        for _ in range(max_attempts):
            new_positions = set()
            while len(new_positions) < actual_count:
                r = random.randint(0, self.rows - 1)
                c = random.randint(0, self.cols - 1)
                pt = (r, c)
                if pt != s and pt != g and pt not in self.obstacles:
                    new_positions.add(pt)

            trial_obstacles = self.obstacles.copy()
            moved_pairs = []

            for old_pos, new_pos in zip(to_move, new_positions):
                trial_obstacles.remove(old_pos)
                trial_obstacles.add(new_pos)
                moved_pairs.append((old_pos, new_pos))

            old_obstacles = self.obstacles
            self.obstacles = trial_obstacles

            if (self.rows * self.cols > 100000) or self.has_valid_path(s, g):
                return moved_pairs
            
            self.obstacles = old_obstacles

        return []