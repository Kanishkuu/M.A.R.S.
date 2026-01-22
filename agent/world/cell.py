# agent/world/cell.py

class Cell:
    """
    Atomic belief unit of the world.
    What the agent believes exists at a location.
    """

    def __init__(self, position):
        self.position = position

        # Internal representation
        self.cell_type = "empty"

        self.objects = []
        self.events = []

        self.risk_level = 0
        self.risk_level = 0
        self.priority = 0
        
        # Generative Agent state
        self.has_drone_visited = False

    # =========================
    # Semantic interface (IMPORTANT)
    # =========================
    @property
    def type(self):
        """
        Cognitive interface.
        All higher modules should use `cell.type`,
        not internal `cell_type`.
        """
        return self.cell_type

    # =========================
    # World updates
    # =========================

    def set_type(self, cell_type):
        self.cell_type = cell_type

        if cell_type == "residential":
            self.priority = 7
            self.risk_level = 3
        elif cell_type == "industrial":
            self.priority = 4
            self.risk_level = 5
        elif cell_type == "danger":
            self.priority = 2
            self.risk_level = 9
        elif cell_type == "restricted":
            self.priority = 1
            self.risk_level = 10

    def add_object(self, obj_name):
        if obj_name not in self.objects:
            self.objects.append(obj_name)

    def remove_object(self, obj_name):
        if obj_name in self.objects:
            self.objects.remove(obj_name)

    # =========================
    # Events
    # =========================

    def add_event(self, event):
        self.events.append(event)

    def clear_events(self):
        self.events = []

    # =========================
    # Natural language view
    # =========================

    def describe(self):
        desc = f"Cell {self.position} is {self.cell_type}."

        if self.objects:
            desc += f" Objects: {', '.join(self.objects)}."

        if self.events:
            event_desc = [e.description for e in self.events]
            desc += f" Events: {', '.join(event_desc)}."

        return desc
