# agent/cognitive_modules/perceive.py
import math


def perceive(drone_state, world, observations=None, memories=None,
             vision_radius=2, att_bandwidth=5):
    """
    Research-grade Perception module.

    Implements:
    - spatial attention (vision radius)
    - attention bandwidth (top-k closest)
    - event abstraction (not raw state dump)

    Input:
        drone_state: DroneState
        world: GridWorld

    Output:
        List[str] of observation sentences (events)
    """

    observations = []
    cx, cy = drone_state.position

    # --- Step 1: get all cells in vision radius ---
    visible_cells = []
    for x in range(world.width):
        for y in range(world.height):
            dist = math.dist([cx, cy], [x, y])
            if dist <= vision_radius:
                visible_cells.append((dist, (x, y)))

    # sort by distance (attention)
    visible_cells.sort(key=lambda x: x[0])

    # apply attention bandwidth
    visible_cells = visible_cells[:att_bandwidth]

    # --- Step 2: generate high-level events ---
    for dist, (x, y) in visible_cells:
        cell = world.get_cell((x, y))
        cell_type = cell.type

        if (x, y) == (cx, cy):
            observations.append(
                f"Drone {drone_state.id} is at ({x},{y}) on {cell_type} cell"
            )
        else:
            observations.append(
                f"At distance {round(dist,1)}, cell ({x},{y}) is {cell_type}"
            )

    # --- Step 3: internal self-state events ---
    observations.append(
        f"Battery level is {round(drone_state.battery,1)} percent"
    )

    if drone_state.current_task:
        observations.append(
            f"Current task is {drone_state.current_task}"
        )

    if drone_state.last_action:
        observations.append(
            f"Last action was {drone_state.last_action}"
        )

    return observations
