# agent/cognitive_modules/execute.py

def execute_action(drone_state, world, observations, memory, action):
    """
    Structured embodiment layer.
    This is the ONLY place where plans affect the world.
    """

    outcome = {
        "action": action,
        "moved": False,
        "battery_before": drone_state.battery,
        "battery_after": drone_state.battery,
        "battery_after": drone_state.battery,
        "position_before": drone_state.position,
        "new_position": drone_state.position,
        "events": [],
        "cell_type": None,
        "failure": False
    }

    action_type = action
    target_pos = None

    if isinstance(action, dict):
        action_type = action["type"]
        target_pos = action.get("target")
    else:
        # Backward compatibility / Fallback
        if action == "move":
            import random
            neighbors = world.neighbors(drone_state.position)
            if neighbors:
                target_pos = random.choice(neighbors)
                action_type = "move"
            else:
                action_type = "idle"
        elif action == "return":
             action_type = "return"
        elif action == "charge":
             action_type = "charge"
        else:
             action_type = action # Fallback for unknown strings

    # --------------------
    # MOVE
    # --------------------
    # --------------------
    # MOVE
    # --------------------
    if action_type == "move":
        # Deterministic target from action dict OR random fallback
        target = target_pos
        
        # If still None (maybe legacy dict without target?)
        if target is None:
             import random
             neighbors = world.neighbors(drone_state.position)
             target = random.choice(neighbors) if neighbors else None

        if target and target in world.grid:
            drone_state.position = target
            drone_state.battery -= 1.5
            
            # Update history (keep last 5)
            drone_state.recent_history.append(target)
            if len(drone_state.recent_history) > 5:
                drone_state.recent_history.pop(0)

            cell = world.get_cell(target)
            cell.has_drone_visited = True # Mark visited

            outcome["moved"] = True
            outcome["new_position"] = target
            outcome["cell_type"] = cell.cell_type
            outcome["events"] = [e.to_dict() for e in cell.events]

        else:
            outcome["failure"] = True

    # --------------------
    # SCAN
    # --------------------
    elif action_type == "scan":
        drone_state.battery -= 0.5
        cell = world.get_cell(drone_state.position)

        outcome["cell_type"] = cell.cell_type
        outcome["events"] = [e.to_dict() for e in cell.events]

    # --------------------
    # CHARGE
    # --------------------
    elif action_type == "charge":
        drone_state.battery = min(100, drone_state.battery + 5)

    # --------------------
    # IDLE
    # --------------------
    elif action_type == "idle":
        pass

    # --------------------
    # Final bookkeeping
    # --------------------
    if drone_state.battery < 0:
        drone_state.battery = 0

    outcome["battery_after"] = drone_state.battery
    drone_state.last_action = action

    return outcome
