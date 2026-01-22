# agent/cognitive_modules/imagine.py

import copy
import random
from agent.drone_state import DroneState


def imagine_step(drone_state, world, action):
    """
    Internal simulation of one step WITHOUT touching real world.
    
    Input:
        drone_state: DroneState (real)
        world: GridWorld (real)
        action: str
    
    Output:
        dict describing imagined outcome
    """

    # Create a shadow copy manually to avoid pickling the 'memory' object (which has locks)
    sim_state = DroneState(
        id=drone_state.id,
        position=drone_state.position,
        battery=drone_state.battery,
        current_task=drone_state.current_task,
        plan=copy.deepcopy(drone_state.plan),
        status=drone_state.status,
        memory=None  # memory not needed for physics simulation
    )
    # We can deepcopy world because it's just data
    sim_world = copy.deepcopy(world)

    cx, cy = sim_state.position
    neighbors = sim_world.neighbors((cx, cy))

    # Parse action
    action_type = action
    target_pos = None

    if isinstance(action, dict):
        action_type = action["type"]
        target_pos = action.get("target")

    # Log action for output
    outcome = {
        "action": action_type,
        "new_position": sim_state.position,
        "battery": sim_state.battery,
        "cell_type": sim_world.get_cell(sim_state.position).type,
        "info_gain": 0
    }

    if action_type == "move":
        # Deterministic move to target if provided
        if target_pos:
            new_pos = target_pos
        elif neighbors:
             # Fallback to random if no target (shouldn't happen with smart planner)
            new_pos = random.choice(neighbors)
        else:
            new_pos = sim_state.position # No move possible

        sim_state.position = new_pos
        sim_state.battery -= 1
        outcome["new_position"] = new_pos
        outcome["cell_type"] = sim_world.get_cell(new_pos).type
        
        # Add target to outcome so planner knows what this means
        if target_pos:
             outcome["action"] = f"move_{target_pos}"

    elif action_type == "return":
        sim_state.position = (0, 0)
        sim_state.battery -= 1
        outcome["new_position"] = (0, 0)
        outcome["cell_type"] = sim_world.get_cell((0, 0)).type

    elif action_type == "charge":
        sim_state.battery = min(100, sim_state.battery + 5)

    # simple epistemic reward
    if outcome["cell_type"] == "unknown":
        outcome["info_gain"] = 2

    outcome["battery"] = sim_state.battery
    return outcome
