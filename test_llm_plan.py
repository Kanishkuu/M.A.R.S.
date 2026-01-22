from agent.cognitive_modules.llm_plan import llm_plan

class DummyDrone:
    def __init__(self, pos, battery):
        self.position = pos
        self.battery = battery


tests = [
    {
        "name": "Low battery",
        "drone": DummyDrone((5, 5), 10),
        "obs": [
            "Drone A is at position (5, 5)",
            "Battery level is 10 percent",
            "Current cell type is empty"
        ],
        "mem": []
    },
    {
        "name": "In danger zone",
        "drone": DummyDrone((7, 2), 80),
        "obs": [
            "Drone A is at position (7, 2)",
            "Battery level is 80 percent",
            "Current cell type is danger",
            "High wind detected"
        ],
        "mem": ["Entered danger zone before"]
    },
    {
        "name": "Healthy exploration",
        "drone": DummyDrone((1, 1), 90),
        "obs": [
            "Drone A is at position (1, 1)",
            "Battery level is 90 percent",
            "Current cell type is empty"
        ],
        "mem": []
    }
]

for t in tests:
    action = llm_plan(t["drone"], t["obs"], t["mem"])
    print(f"{t['name']} → {action}")
