from agent.memory_structures.associative_memory import AssociativeMemory

memory = AssociativeMemory(agent_id="A")

memory.add("Drone encountered strong wind in zone 2", importance=5)
memory.add("Residential zones are high priority", importance=8)
memory.add("Battery dropped below 30 percent", importance=7)

results = memory.retrieve("wind risk")

print("\nRetrieved memories:")
for m in results:
    print(m)
