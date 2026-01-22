# agent/training/train_risk_model.py
import json
import torch
import torch.nn as nn
import torch.optim as optim
import glob
from agent.models.risk_model import RiskModel


def load_all_logs(log_dir="logs"):
    X = []
    y = []

    for file in glob.glob(f"{log_dir}/*.jsonl"):
        with open(file) as f:
            for line in f:
                row = json.loads(line)
                state = [
                    row["position"][0],
                    row["position"][1],
                    row["battery"] / 100.0
                ]
                reward = row["reward"]

                X.append(state)
                y.append([1 - reward])

    return torch.tensor(X, dtype=torch.float32), \
           torch.tensor(y, dtype=torch.float32)


def train(log_dir="logs", epochs=50):
    X, y = load_all_logs(log_dir)

    model = RiskModel(input_dim=X.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        pred = model(X)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch} | Loss {loss.item():.4f}")

    torch.save(model.state_dict(), "risk_model.pt")
    print("Saved risk_model.pt")


if __name__ == "__main__":
    train()
