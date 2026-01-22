import torch

def encode_state(drone_state, world):
    """
    Converts world + drone into numeric vector.
    """
    cell = world.get_cell(drone_state.position)

    vec = [
        drone_state.position[0],
        drone_state.position[1],
        drone_state.battery / 100.0,
        cell.wind,
        cell.risk_level,
        cell.population_density
    ]

    return torch.tensor(vec, dtype=torch.float32)
