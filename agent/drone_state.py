# agent/drone_state.py
from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Any


@dataclass
class DroneState:
    """
    Represents the internal state of a drone agent.
    This is a pure state container (no cognition logic).
    """

    # Identity
    id: str

    # Physical state
    position: Tuple[int, int] = (0, 0)
    battery: float = 100.0

    # Cognitive state
    current_task: Optional[str] = None
    plan: List[str] = field(default_factory=list)
    status: str = "idle"   # idle, moving, scanning, returning, charging

    # Memory interface
    memory: Optional[Any] = None

    # For reflection / debugging
    # For reflection / debugging
    last_action: Optional[str] = None
    
    # Navigation History (Loop Prevention)
    recent_history: List[Tuple[int, int]] = field(default_factory=list)
