# agent/analysis/cli.py
import json
import time
import os


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def pretty_print_step(step):
    print("========================================")
    print(f"TIME STEP: {step['time']}")
    print("========================================\n")

    print("STATE")
    print(" Position:", step["state"]["position"])
    print(" Battery :", step["state"]["battery"], "%\n")

    print("OBSERVATIONS")
    for o in step["observations"]:
        print(" -", o)
    print()

    print("RETRIEVED MEMORY")
    print(step["retrieved"])
    print()

    print("IMAGINED FUTURES")
    print("IMAGINED FUTURES")
    # Check if it's a dict of outcomes (multiple) or single outcome
    # Heuristic: if values are dicts, it's multiple.
    imagined = step["imagined"]
    if imagined and isinstance(next(iter(imagined.values())), dict):
        for action, outcome in imagined.items():
            print(f"\n Action: {action}")
            for k, v in outcome.items():
                print(f"   {k}: {v}")
    else:
        # Single outcome
        print(f"\n Action: {step.get('proposed_action', 'unknown')}")
        for k, v in imagined.items():
            print(f"   {k}: {v}")

    print("\nCHOSEN ACTION")
    print(" ", step["chosen_action"])
    print()

    print("EXPLANATION")
    print(" ", step["explanation"])
    print()

    print("OUTCOME")
    for k, v in step["outcome"].items():
        print(f" {k}: {v}")
    print()

    print("REFLECTION")
    print(" ", step["reflection"])
    print("\n========================================\n")


def replay(log_file, delay=0.5):
    with open(log_file) as f:
        lines = f.readlines()

    for line in lines:
        step = json.loads(line)
        clear()
        pretty_print_step(step)
        time.sleep(delay)
