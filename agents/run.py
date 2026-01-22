from agents.decision_agent import DecisionAgent

# -----------------------------
# Create agents
# -----------------------------
agents = [
    DecisionAgent(agent_id="agent_1", goal="person"),
    DecisionAgent(agent_id="agent_2", goal="tv"),
    DecisionAgent(agent_id="agent_3", goal="bed"),
]

# Give agents awareness of the team (for future agent-agent questioning)
for a in agents:
    a.team = agents

STEPS = 3

# -----------------------------
# Interactive CLI chat
# -----------------------------
def interactive_chat(agents):
    print("\n--- Interactive Agent Chat ---")
    print("Format: agent_id: question")
    print("Example: agent_1: why are you uncertain?")
    print("Type 'exit' to quit.\n")

    agent_map = {a.agent_id: a for a in agents}

    while True:
        user_input = input("> ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("Exiting chat.")
            break

        if ":" not in user_input:
            print("Invalid format. Use: agent_id: question")
            continue

        agent_id, question = user_input.split(":", 1)
        agent_id = agent_id.strip()
        question = question.strip()

        if agent_id not in agent_map:
            print(f"No such agent: {agent_id}")
            continue

        reply = agent_map[agent_id].answer(question)
        print(reply)

# -----------------------------
# Simulation loop
# -----------------------------
for step in range(STEPS):
    print(f"\n================ STEP {step} ================\n")

    for agent in agents:
        scored, choice = agent.decide()

        # If no valid decision (budget exhausted etc.)
        if not choice:
            print(f"[Agent {agent.agent_id}] No viable targets this step.")
            continue

        print(f"[Agent {agent.agent_id}] Goal: '{agent.goal}'")
        print("Top candidates:")

        for c in scored[:3]:
            print(
                f"  {c['frame']} | "
                f"sem={c['semantic']:.3f} "
                f"nov={c['novelty']:.3f} "
                f"dist={c['distance']:.3f} "
                f"sup={c['support']:.3f} "
                f"→ score={c['score']:.3f}"
            )

        print(f"SELECTED → {choice['frame']}")

# -----------------------------
# Enter interactive mode
# -----------------------------
interactive_chat(agents)
