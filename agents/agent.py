import math
import time
import uuid
from typing import List
from qdrant_client import QdrantClient

COLLECTION = "arc_world"


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return tuple(v / norm for v in vec)


class Agent:
    def __init__(
        self,
        agent_id: str,
        role: str,
        start_pos: tuple,
        client: QdrantClient,
        step_size: float = 1.0,
    ):
        self.id = agent_id
        self.role = role
        self.position = start_pos
        self.client = client
        self.step_size = step_size

        self.energy = 100
        self.visited = set()

        self.role_weights = self._init_role_weights()

    def _init_role_weights(self):
        if self.role == "scout":
            return dict(semantic=0.5, distance=0.2, confidence=0.2, revisit=0.1)
        if self.role == "medic":
            return dict(semantic=0.4, distance=0.2, confidence=0.35, revisit=0.05)
        if self.role == "mapper":
            return dict(semantic=0.3, distance=0.3, confidence=0.1, revisit=0.3)
        return dict(semantic=0.4, distance=0.2, confidence=0.2, revisit=0.2)

    # ---------------- QDRANT QUERY ---------------- #

    def query_memory(self, query_vector, limit=10):
        return self.client.search(
            collection_name=COLLECTION,
            query_vector=query_vector,
            limit=limit,
            with_payload=True,
        )

    # ---------------- SCORING ---------------- #

    def score_point(self, point):
        payload = point.payload
        pos = (payload["x"], payload["y"], payload["z"])

        dist = euclidean(self.position, pos)
        similarity = point.score
        confidence = payload.get("confidence", 0.5)

        revisit_penalty = 1.0 if point.id in self.visited else 0.0

        w = self.role_weights

        score = (
            w["semantic"] * similarity
            + w["distance"] * (1 / (1 + dist))
            + w["confidence"] * confidence
            - w["revisit"] * revisit_penalty
        )
        return score

    # ---------------- MOVE ---------------- #

    def move_towards(self, target_pos):
        direction = normalize(
            (
                target_pos[0] - self.position[0],
                target_pos[1] - self.position[1],
                target_pos[2] - self.position[2],
            )
        )

        self.position = (
            self.position[0] + direction[0] * self.step_size,
            self.position[1] + direction[1] * self.step_size,
            self.position[2] + direction[2] * self.step_size,
        )

        self.energy -= 1

    # ---------------- GOSSIP ---------------- #

    def gossip_update(self, point):
        payload = point.payload
        verified = payload.get("verified_by", [])

        if self.id not in verified:
            verified.append(self.id)
            payload["verified_by"] = verified
            payload["confidence"] = min(payload.get("confidence", 0.5) + 0.1, 1.0)

            self.client.set_payload(
                collection_name=COLLECTION,
                payload=payload,
                points=[point.id],
            )

    # ---------------- MAIN STEP ---------------- #

    def step(self, query_vector):
        if self.energy <= 0:
            print(f"[{self.id}] out of energy")
            return

        points = self.query_memory(query_vector)

        if not points:
            print(f"[{self.id}] no candidates")
            return

        scored = [(self.score_point(p), p) for p in points]
        scored.sort(key=lambda x: x[0], reverse=True)

        best_score, best_point = scored[0]
        payload = best_point.payload
        target_pos = (payload["x"], payload["y"], payload["z"])

        self.move_towards(target_pos)
        self.visited.add(best_point.id)
        self.gossip_update(best_point)

        print(
            f"[{self.id} | {self.role}] → {payload.get('caption','?')} "
            f"@ {target_pos} | score={best_score:.3f} | pos={self.position}"
        )
