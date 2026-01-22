# simulate.py

import time

from agent.world.airspace import Airspace
from agent.drone_state import DroneState
from agent.memory_structures.associative_memory import AssociativeMemory

from agent.cognitive_modules.perceive import perceive
from agent.cognitive_modules.retrieve import retrieve
from agent.cognitive_modules.llm_plan import llm_plan
from agent.cognitive_modules.imagine import imagine_step
from agent.cognitive_modules.evaluate import evaluate_imaginations
from agent.cognitive_modules.execute import execute_action
from agent.cognitive_modules.reflect import reflect_step

from agent.analysis.logger import Logger
from agent.analysis.cli import clear, pretty_print_step


def main():
    # -----------------------
    # World
    # -----------------------
    world = Airspace(width=10, height=10)

    world.get_cell((4, 4)).set_type("residential")
    world.get_cell((7, 2)).set_type("danger")
    world.get_cell((1, 8)).set_type("industrial")

    world.inject_event((7, 2), "High wind", severity=3)

    # -----------------------
    # Agent
    # -----------------------
    memory = AssociativeMemory(agent_id="A")
    
    # --- BOOTSTRAP MEMORY (For Demo) ---
    print("Injecting bootstrap memories...")
    memory.add("The industrial sector at (1, 8) contains valuable data.", importance=10.0)
    memory.add("The area around (7, 2) has high wind and is DANGEROUS.", importance=10.0)
    memory.add("Residential areas are generally safe for navigation.", importance=5.0)
    # -----------------------------------
    drone = DroneState(
        id="A",
        position=(0, 0),
        battery=100
    )
    drone.memory = memory


    # -----------------------
    # Logger
    # -----------------------
    logger = Logger()

    print("\n=== Simulation started ===\n")

    # -----------------------
    # Main loop
    # -----------------------
    for t in range(50):
        print(f"\n--- Step {t} ---")

        # 1. Perceive
        observations = perceive(drone, world)

        # 2. Retrieve
        retrieved = retrieve(drone, observations)

        # 3. LLM proposes candidate action
        # 3. LLM proposes candidate action
        # Feature: Allow USER overrides via CLI
        print(f"\n[USER CONTROL] Press ENTER to let Agent decide, or type command (e.g. 'move (1,0)', 'return').")
        try:
            user_input = input(">> ").strip()
        except EOFError:
            user_input = ""

        if user_input:
            # Parse user override
            if user_input.startswith("move"):
                try:
                    target_str = user_input.replace("move", "").strip()
                    if target_str:
                         target = eval(target_str)
                         proposed_action = {"type": "move", "target": target}
                    else:
                         proposed_action = {"type": "move", "target": None} # Random
                except:
                    print("Invalid move format. Using agent.")
                    proposed_action = llm_plan(drone, world, observations, retrieved)
            elif user_input == "return":
                proposed_action = {"type": "return"}
            elif user_input == "charge":
                proposed_action = {"type": "charge"}
            else:
                print(f"Unknown command '{user_input}'. Letting agent decide.")
                proposed_action = llm_plan(drone, world, observations, retrieved)
        else:
            # User pressed Enter -> Agent thinks
            proposed_action = llm_plan(drone, world, observations, retrieved)

        # 4. Imagine outcomes
        imagined = imagine_step(drone, world, proposed_action)

        # 5. Evaluate (trivial for now, single action)
        best_action = proposed_action
        explanation = best_action.get("reasoning", f"LLM chose '{best_action.get('type')}' based on current state.")

        # 6. Execute
        outcome = execute_action(drone, world, observations, memory, best_action)

        # 7. Reflect
        reflection = reflect_step(drone, memory, outcome)

        # 8. Log everything
        logger.log({
            "time": t,
            "state": {
                "position": drone.position,
                "battery": drone.battery
            },
            "observations": observations,
            "retrieved": retrieved,
            "proposed_action": proposed_action,
            "imagined": imagined,
            "chosen_action": best_action,
            "explanation": explanation,
            "outcome": outcome,
            "reflection": reflection
        })

        # 9. Print CLI trace
        step_data = {
            "time": t,
            "state": {
                "position": drone.position,
                "battery": drone.battery
            },
            "observations": observations,
            "retrieved": retrieved,
            "proposed_action": proposed_action,
            "imagined": imagined,
            "chosen_action": best_action,
            "explanation": explanation,
            "outcome": outcome,
            "reflection": reflection
        }
        
        clear()
        pretty_print_step(step_data)

        # 10. World evolves
        world.step_world()
        time.sleep(2.0) # Slow down for demo viewing

    logger.close()
    print("\n=== Simulation finished ===\n")


if __name__ == "__main__":
    main()
