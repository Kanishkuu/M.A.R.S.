# agent/cognitive_modules/retrieve.py
import time
import math


def compute_recency(timestamp, now, decay_rate=0.01):
    """
    Exponential recency decay.
    More recent memories -> higher score.
    """
    delta = now - timestamp
    return math.exp(-decay_rate * delta)


def normalize(values):
    """
    Min-max normalize a list of floats to [0,1].
    """
    if not values:
        return values
    min_v = min(values)
    max_v = max(values)
    if max_v - min_v == 0:
        return [0.5 for _ in values]
    return [(v - min_v) / (max_v - min_v) for v in values]


def retrieve(drone_state, observations,
             k=10, w_recency=0.3, w_relevance=0.5, w_importance=0.2):
    """
    Research-grade retrieval module.

    Pipeline:
    1. Use vector DB to get semantically relevant candidates.
    2. Compute cognitive scores:
        - recency
        - importance
        - relevance
    3. Combine scores with weighted sum.
    4. Return ranked memories + full score breakdown.

    Returns:
        List of dicts:
        {
          "text": str,
          "final_score": float,
          "recency": float,
          "relevance": float,
          "importance": float
        }
    """

    # ---- Step 1: Build query ----
    query_parts = []
    if drone_state.current_task:
        query_parts.append(drone_state.current_task)
    query_parts.extend(observations)

    query = " ".join(query_parts)

    # ---- Step 2: Candidate generation (Qdrant) ----
    # Get more than k so cognitive scoring can re-rank
    candidates = drone_state.memory.retrieve(query, limit=50)

    if not candidates:
        return []

    now = time.time()

    recency_scores = []
    relevance_scores = []
    importance_scores = []

    # ---- Step 3: Extract raw cognitive components ----
    for c in candidates:
        ts = c.get("timestamp", now)
        imp = c.get("importance", 1.0)
        rel = c.get("score", 0.0)  # similarity from Qdrant

        recency_scores.append(compute_recency(ts, now))
        relevance_scores.append(rel)
        importance_scores.append(imp)

    # ---- Step 4: Normalize each component ----
    recency_norm = normalize(recency_scores)
    relevance_norm = normalize(relevance_scores)
    importance_norm = normalize(importance_scores)

    # ---- Step 5: Combine into final salience ----
    results = []
    for i, c in enumerate(candidates):
        final_score = (
            w_recency * recency_norm[i] +
            w_relevance * relevance_norm[i] +
            w_importance * importance_norm[i]
        )

        results.append({
            "text": c["text"],
            "final_score": final_score,
            "recency": recency_norm[i],
            "relevance": relevance_norm[i],
            "importance": importance_norm[i],
        })

    # ---- Step 6: Rank and return top-k ----
    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results[:k]
