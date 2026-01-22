# agent/analysis/trace_viewer.py
import json

def show_last_trace(log_file):
    with open(log_file) as f:
        lines = f.readlines()

    last = json.loads(lines[-1])

    print("\n========== AGENT TRACE ==========")
    print("\nSTATE:")
    print(last["state"])

    print("\nOBSERVATIONS:")
    for o in last["observations"]:
        print(" -", o)

    print("\nRETRIEVED MEMORY:")
    print(last["retrieved"])

    print("\nIMAGINED FUTURES:")
    for k, v in last["imagined"].items():
        print(f"\nAction: {k}")
        print(v)

    print("\nCHOSEN ACTION:", last["chosen_action"])
    print("\nEXPLANATION:", last["explanation"])
    print("\nOUTCOME:", last["outcome"])
    print("\nREFLECTION:", last["reflection"])
    print("================================\n")
