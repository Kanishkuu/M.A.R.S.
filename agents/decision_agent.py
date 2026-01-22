import re
import math
from ingest.embedding_utils import embed_text
from qdrant_vdb.client import get_client, COLLECTION

MESSAGE_BOARD = []

def frame_index(frame_name: str) -> int:
    m = re.search(r"frame_(\d+)", frame_name)
    return int(m.group(1)) if m else -1


def euclidean(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class DecisionAgent:
    def __init__(
        self,
        agent_id: str,
        goal: str,
        k: int = 10,
        weights=None,
        start_pos=(0.0, 0.0),
        budget=50.0,
    ):
        self.agent_id = agent_id
        self.goal = goal
        self.k = k
        self.client = get_client()

        # --- Spatial state ---
        self.x, self.y = start_pos
        self.budget = budget
        self.visited_positions = []
        self.last_choice = None

        self.weights = weights or {
            "semantic": 1.0,
            "novelty": 0.7,
            "distance": 0.5,
            "support": 0.6,
        }

    def say(self, message: str):
        line = f"[Agent {self.agent_id}]: {message}"
        MESSAGE_BOARD.append(line)
        print(line)

    def assess_uncertainty(self, payload):
        reasons = []

        # Low visibility (dark)
        brightness = payload.get("brightness", 1.0)
        if brightness < 0.3:
            reasons.append("low visibility (dark scene)")

        # Cluttered environment
        clutter = payload.get("clutter", 0.0)
        if clutter > 0.25:
            reasons.append("cluttered environment")

        # Agent disagreement proxy
        visited_by = payload.get("visited_by", [])
        confidence = payload.get("confidence", 0.5)
        if len(visited_by) > 1 and confidence < 0.6:
            reasons.append("agent disagreement")

        return reasons


    # -----------------------------
    # Core decision step
    # -----------------------------
    def decide(self):
        query_vec = embed_text(self.goal).tolist()

        results = self.client.search(
            collection_name=COLLECTION,
            query_vector=query_vec,
            limit=self.k,
            with_payload=True,
        )

        scored = []
        for r in results:
            payload = r.payload

            target = (payload["x"], payload["y"])
            agent_pos = (self.x, self.y)

            travel_cost = euclidean(agent_pos, target)

            # Skip unreachable targets
            if travel_cost > self.budget:
                continue

            semantic = r.score
            novelty = self._novelty(target)
            distance_score = 1.0 / (1.0 + travel_cost)
            support = self._support(payload)

            decision_score = (
                self.weights["semantic"] * semantic
                + self.weights["novelty"] * novelty
                + self.weights["distance"] * distance_score
                + self.weights["support"] * support
            )

            scored.append(
                {
                    "frame": payload["frame"],
                    "target": target,
                    "semantic": semantic,
                    "novelty": novelty,
                    "distance": distance_score,
                    "support": support,
                    "travel_cost": travel_cost,
                    "score": decision_score,
                    "payload": payload,
                }
            )

        if not scored:
            return [], None

        scored.sort(key=lambda x: x["score"], reverse=True)
        choice = scored[0]
        self.last_choice = choice
        # -----------------------------
        # Agent conversation: discovery
        # -----------------------------
        x, y = choice["target"]
        conf = choice["payload"].get("confidence", 0.5)

        self.say(
            f"I found something related to '{self.goal}' "
            f"near ({x:.1f}, {y:.1f}). Confidence: {conf:.2f}"
        )

        # -----------------------------
        # Agent conversation: uncertainty
        # -----------------------------
        uncertainties = self.assess_uncertainty(choice["payload"])
        if uncertainties:
            self.say(
                "Caution — results here may be unreliable due to "
                + ", ".join(uncertainties)
            )

        # -----------------------------
        # Commit movement + memory
        # -----------------------------
        self._commit(choice)
        return scored, choice

    def answer(self, question: str):
        if not self.last_choice:
            return f"[Agent {self.agent_id}]: I haven’t made any decisions yet."

        payload = self.last_choice["payload"]
        confidence = payload.get("confidence", 0.5)
        brightness = payload.get("brightness", 1.0)
        clutter = payload.get("clutter", 0.0)
        visited_by = payload.get("visited_by", [])

        q = question.lower()

        # -----------------------------
        # INTENT: certainty / confirmation
        # -----------------------------
        if any(x in q for x in ["for sure", "certain", "confirm", "sure"]):
            if confidence > 0.8 and brightness > 0.3:
                return (
                    f"[Agent {self.agent_id}]: I am fairly confident. "
                    f"Confidence is {confidence:.2f}, but I still recommend caution."
                )
            else:
                return (
                    f"[Agent {self.agent_id}]: Not for sure. "
                    f"Confidence is {confidence:.2f} and conditions are not ideal."
                )

        # -----------------------------
        # INTENT: uncertainty
        # -----------------------------
        if any(x in q for x in ["why", "uncertain", "unsure", "risk"]):
            reasons = []

            if brightness < 0.3:
                reasons.append("the scene is dark")
            if clutter > 0.25:
                reasons.append("the area is cluttered")
            if len(visited_by) > 1 and confidence < 0.7:
                reasons.append("other agents are not fully aligned")

            if not reasons:
                reasons.append("visual evidence is reasonably clear")

            return f"[Agent {self.agent_id}]: I am uncertain because " + ", ".join(reasons) + "."

        # -----------------------------
        # INTENT: escalation
        # -----------------------------
        if any(x in q for x in ["escalate", "priority", "report", "send"]):
            if confidence > 0.8 and brightness > 0.3:
                return f"[Agent {self.agent_id}]: Yes, this should be escalated."
            else:
                return f"[Agent {self.agent_id}]: I recommend further verification first."

        # -----------------------------
        # INTENT: what did you see
        # -----------------------------
        if any(x in q for x in ["what did you see", "what is this", "what did you find"]):
            x, y = self.last_choice["target"]
            return (
                f"[Agent {self.agent_id}]: I detected something related to '{self.goal}' "
                f"near ({x:.1f}, {y:.1f}) with confidence {confidence:.2f}."
            )

        # -----------------------------
        # FALLBACK (human, not robotic)
        # -----------------------------
        return (
            f"[Agent {self.agent_id}]: I don’t have enough information to answer that clearly. "
            f"You can ask about confidence, uncertainty, or escalation."
        )
        
        # -----------------------------
        # Spatial novelty
        # -----------------------------
    def _novelty(self, target):
        if not self.visited_positions:
            return 1.0
        d = min(euclidean(target, p) for p in self.visited_positions)
        return min(d / 10.0, 1.0)

    # -----------------------------
    # Gossip support
    # -----------------------------
    def _support(self, payload):
        return len(payload.get("visited_by", [])) / 3.0

    # -----------------------------
    # Commit movement + memory
    # -----------------------------
    def _commit(self, choice):
        payload = choice["payload"]
        target = choice["target"]
        cost = choice["travel_cost"]

        # --- Move agent ---
        self.x, self.y = target
        self.budget -= cost
        self.visited_positions.append(target)

        # --- Gossip update ---
        visited_by = payload.get("visited_by", [])
        if self.agent_id not in visited_by:
            visited_by.append(self.agent_id)

        payload["visited_by"] = visited_by
        payload["confidence"] = min(1.0, payload.get("confidence", 0.5) + 0.1)
        uncertainties = self.assess_uncertainty(payload)

        if uncertainties:
            self.say(
                "Confirming location, but uncertainty remains: "
                + ", ".join(uncertainties)
            )

        if len(payload.get("visited_by", [])) > 1:
            self.say(
                f"I’m confirming this location with others: {payload['visited_by']}"
            )

        self.client.set_payload(
            collection_name=COLLECTION,
            payload=payload,
            points=[payload["id"]],
        )

        flags = self.risk_flags(payload)
        if flags:
            self.say(
                "Caution: this area may be unreliable due to " + ", ".join(flags)
            )

    def risk_flags(self, payload):
        flags = []

        if payload.get("brightness", 1.0) < 0.3:
            flags.append("low visibility (dark)")

        if payload.get("clutter", 0.0) > 0.25:
            flags.append("cluttered scene")

        if len(payload.get("visited_by", [])) > 1 and payload.get("confidence", 0) < 0.6:
            flags.append("agent disagreement")

        return flags

