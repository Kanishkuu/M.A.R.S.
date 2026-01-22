# simulate.py

import time
from agent.world.curriculum import generate_world
from agent.cognitive_modules.perceive import perceive
from agent.cognitive_modules.retrieve import retrieve
from agent.cognitive_modules.plan import plan
from agent.cognitive_modules.execute import execute_action
from agent.cognitive_modules.reflect import reflect_step
from agent.agent_state import DroneState
from agent.memory_structures.associative_memory import AssociativeMemory
from agent.analysis.logger import Logger
from agent.analysis.reward import compute_reward


def main():
    logger = Logger()

    # -------- CURRICULUM LOOP --------
    for level in range(10):
        print(f"\n================ LEVEL {level} ================")

        world = generate_world(level)

        memory = AssociativeMemory(agent_id="A")
        drone = DroneState(
            drone_id="A",
            start_position=(0, 0),
            memory=memory
        )

        # -------- EPISODE LOOP --------
        for t in range(100):
            print(f"\n--- Time step {t} ---")

            # 1. Perceive
            observations = perceive(drone, world)

            # 2. Retrieve
            memories = retrieve(drone, observations)

            # 3. Plan
            action = plan(drone, observations, memories)
            print("Plan:", action)

            # 4. Execute
            outcome = execute_action(drone, world, action)
            print("Outcome:", outcome)

            # 5. Reflect
            reflection = reflect_step(drone, memory, outcome)
            print("Reflection:", reflection)

            # 6. Reward (learned)
            reward = compute_reward(drone, world)
            print("Reward:", reward)

            # 7. Log
            logger.log({
                "level": level,
                "time": t,
                "position": drone.position,
                "battery": drone.battery,
                "observations": observations,
                "action": action,
                "outcome": outcome,
                "reward": reward,
                "retrieved_memories": memories,
                "reflection": reflection
            })

            # 8. World evolves
            world.step_world()
            time.sleep(0.05)

    logger.close()


if __name__ == "__main__":
    main()
