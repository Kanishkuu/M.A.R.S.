# agent/world/airspace.py
from agent.world.cell import Cell
from agent.world.event import WorldEvent
import random


class Airspace:
    """
    Belief-state world model for drone cognition.
    Not physics. Not rendering.
    This is what the agent THINKS the world is.
    """

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.grid = {}

        # Initialize cells
        for x in range(width):
            for y in range(height):
                self.grid[(x, y)] = Cell(position=(x, y))

    # ---------------------------
    # Core World Interface
    # ---------------------------

    def get_cell(self, pos):
        return self.grid.get(pos, None)

    def neighbors(self, pos):
        x, y = pos
        candidates = [
            (x+1, y), (x-1, y),
            (x, y+1), (x, y-1)
        ]
        return [
            p for p in candidates
            if p in self.grid
        ]

    def get_events(self, pos):
        cell = self.get_cell(pos)
        return cell.events if cell else []

    # ---------------------------
    # World Dynamics
    # ---------------------------

    def apply_action(self, drone, action):
        """
        Applies an action to the world.
        Returns execution outcome (for Reflect).
        """

        outcome = {
            "action": action,
            "moved": False
        }

        if action["type"] == "move":
            new_pos = action["target"]

            if new_pos in self.grid:
                drone.position = new_pos
                outcome["moved"] = True
                outcome["new_position"] = new_pos
                outcome["cell_type"] = self.get_cell(new_pos).cell_type

        if action["type"] == "scan":
            cell = self.get_cell(drone.position)
            outcome["cell_type"] = cell.cell_type
            outcome["events"] = cell.events

        return outcome

    # ---------------------------
    # Event Injection
    # ---------------------------

    def inject_event(self, pos, description, severity=1):
        """
        Inject external world event.
        Example: wind, obstacle, signal loss.
        """
        if pos in self.grid:
            event = WorldEvent(
                description=description,
                severity=severity
            )
            self.grid[pos].events.append(event)

    # ---------------------------
    # World Evolution (optional)
    # ---------------------------

    def step_world(self):
        """
        Stochastic world dynamics.
        Example: random wind events.
        """

        if random.random() < 0.1:
            x = random.randint(0, self.width-1)
            y = random.randint(0, self.height-1)
            self.inject_event(
                (x, y),
                description="Strong wind gust",
                severity=3
            )
