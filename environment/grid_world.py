# environment/grid_world.py
import random
from typing import Tuple, Dict, List


class Cell:
    """
    A single cell in the grid world.
    """
    def __init__(self, cell_type="empty"):
        self.type = cell_type  # 'empty', 'residential', 'risky'
        self.visited = False


class GridWorld:
    """
    A simple 2D grid world for drone experiments.
    """

    def __init__(self, width=10, height=10, seed=0):
        random.seed(seed)
        self.width = width
        self.height = height
        self.grid = [[Cell() for _ in range(width)] for _ in range(height)]
        self.drones: Dict[str, Tuple[int, int]] = {}

        self._place_zones()

    def _place_zones(self):
        """
        Procedurally place residential and risky zones.
        """
        num_residential = max(1, (self.width * self.height) // 15)
        num_risky = max(1, (self.width * self.height) // 20)

        for _ in range(num_residential):
            x = random.randrange(self.width)
            y = random.randrange(self.height)
            self.grid[y][x].type = "residential"

        for _ in range(num_risky):
            x = random.randrange(self.width)
            y = random.randrange(self.height)
            self.grid[y][x].type = "risky"

    # --- Core API ---

    def add_drone(self, drone_id: str, pos: Tuple[int, int]):
        self.drones[drone_id] = pos

    def get_cell(self, pos: Tuple[int, int]) -> Cell:
        x, y = pos
        return self.grid[y][x]

    def neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        x, y = pos
        n = []
        for dx, dy in [(0,1), (1,0), (0,-1), (-1,0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                n.append((nx, ny))
        return n

    def move(self, drone_id: str, new_pos: Tuple[int, int]):
        """
        Move drone to a new position if valid.
        """
        if drone_id not in self.drones:
            return {"ok": False, "reason": "unknown_drone"}

        x, y = new_pos
        if not (0 <= x < self.width and 0 <= y < self.height):
            return {"ok": False, "reason": "out_of_bounds"}

        self.drones[drone_id] = new_pos
        cell = self.get_cell(new_pos)
        cell.visited = True

        return {
            "ok": True,
            "cell_type": cell.type
        }

    # --- Debug / analysis ---

    def summary(self):
        """
        Count how many cells of each type exist.
        """
        counts = {"empty": 0, "residential": 0, "risky": 0}
        for row in self.grid:
            for cell in row:
                counts[cell.type] += 1
        return counts
