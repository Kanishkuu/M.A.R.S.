# agent/control/action_selector.py
from agent.analysis.state_encoder import encode_state
import torch


def select_action(drone_state, world, candidate_actions, risk_model):
    """
    Choose action with minimal predicted risk.
    """

    best_action = None
    lowest_risk = float("inf")

    for action in candidate_actions:
        # simulate next state (cheap approximation)
        simulated_state = drone_state.copy()
        world.simulate(simulated_state, action)

        state_vec = encode_state(simulated_state, world)

        with torch.no_grad():
            risk = risk_model(state_vec).item()

        if risk < lowest_risk:
            lowest_risk = risk
            best_action = action

    return best_action, lowest_risk
