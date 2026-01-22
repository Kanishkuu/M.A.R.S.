from agent.cognitive_modules.rollout import rollout

def evaluate_imaginations(drone_state, world, actions):
    scored = []

    for a in actions:
        traj = rollout(drone_state, world, a, depth=3)
        score = 0

        for step in traj:
            if step["cell_type"] == "danger":
                score -= 5
            if step["battery"] <= 0:
                score -= 100
            score += step.get("info_gain", 0)

        scored.append((a, score, traj))

    best = max(scored, key=lambda x: x[1])
    return best[0], best
