import time
import uuid
import numpy as np
from qdrant_client import QdrantClient
from agents.agent import Agent

# ---------------- SETUP ---------------- #

client = QdrantClient(host="localhost", port=6333)
COLLECTION = "arc_world"

# Dummy role embeddings (replace with real CLIP text embeddings later)
ROLE_QUERIES = {
    "scout": np.random.rand(512).tolist(),
    "medic": np.random.rand(512).tolist(),
    "mapper": np.random.rand(512).tolist(),
}

agents = [
    Agent(str(uuid.uuid4())[:6], "scout", (0, 0, 0), client),
    Agent(str(uuid.uuid4())[:6], "medic", (2, 0, 0), client),
    Agent(str(uuid.uuid4())[:6], "mapper", (-2, 0, 0), client),
]

# ---------------- SIMULATION LOOP ---------------- #

MAX_STEPS = 30

for t in range(MAX_STEPS):
    print(f"\n--- STEP {t} ---")
    for agent in agents:
        agent.step(ROLE_QUERIES[agent.role])
    time.sleep(0.5)
