# agent/cognitive_modules/rollout.py

from agent.cognitive_modules.imagine import imagine_step
import copy


def rollout(drone_state, world, action, depth=3):
    """
    Simulate a trajectory of length `depth`
    """
    sim_state = copy.deepcopy(drone_state)
    sim_world = copy.deepcopy(world)

    trajectory = []

    curr_action = action

    for t in range(depth):
        out = imagine_step(sim_state, sim_world, curr_action)
        trajectory.append(out)

        # update state manually
        sim_state.position = out["new_position"]
        sim_state.battery = out["battery"]

        # greedy next action (simple)
        if sim_state.battery < 20:
            curr_action = "return"
        else:
            curr_action = "move"

    return trajectory
