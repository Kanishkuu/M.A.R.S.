from agent.models.risk_model import RiskModel
from agent.analysis.state_encoder import encode_state
import torch

risk_model = RiskModel(input_dim=6)
risk_model.load_state_dict(torch.load("risk_model.pt"))
risk_model.eval()

def compute_reward(drone_state, world):
    state_vec = encode_state(drone_state, world)

    with torch.no_grad():
        risk = risk_model(state_vec).item()

    reward = 1.0 - risk
    return reward
