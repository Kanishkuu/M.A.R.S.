# agent/world/event.py
from datetime import datetime


class WorldEvent:
    """
    A dynamic event in the world.
    This is not just a string — it's a structured experience.
    """

    def __init__(self, description, severity=1, metadata=None):
        self.description = description
        self.severity = severity
        self.time = datetime.now()

        # Optional structured info
        self.metadata = metadata or {}

    def to_text(self):
        """
        Natural language form for perception.
        """
        return f"Event: {self.description} (severity {self.severity})"

    def to_dict(self):
        """
        Structured form for logging / learning.
        """
        return {
            "description": self.description,
            "severity": self.severity,
            "time": self.time.isoformat(),
            "metadata": self.metadata
        }
