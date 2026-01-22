# agent/drone_agent.py
from agent.drone_state import DroneState
from agent.cognitive_modules import perceive as perceive_mod
from agent.memory_structures.associative_memory import AssociativeMemory
import csv, time, os

class DroneAgent:
    def __init__(self, drone_id: str, start_pos=(0,0)):
        self.state = DroneState(id=drone_id, position=start_pos)
        self.state.memory_agent = AssociativeMemory(agent_id=drone_id)
        # simple run log file
        self.log_file = f"storage/run_logs/{drone_id}.csv"
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        with open(self.log_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time","drone","event","detail"])

    def step(self, world):
        # Perceive
        obs_lines = perceive_mod.perceive(self.state, world)
        for o in obs_lines:
            self.state.memory_agent.add(o, importance=1.0, memory_type="observation")
            self._append_log("perceive", o)

        # Retrieve (placeholder)
        retrieved = self.state.memory_agent.retrieve("wind risk", limit=3)
        self._append_log("retrieve", str(retrieved[:3]))

        # Plan (placeholder) -> naive: move randomly to neighbor
        neighbors = world.neighbors(self.state.position)
        if neighbors:
            target = neighbors[0]
            plan_text = f"move_to {target}"
            self.state.plan = [plan_text]
            self._append_log("plan", plan_text)

        # Execute: perform one action from plan
        if self.state.plan:
            action = self.state.plan.pop(0)
            if action.startswith("move_to"):
                target = eval(action.split(" ",1)[1])
                result = world.move(self.state.id, target)
                self.state.position = target
                self.state.battery -= 1.0
                self._append_log("execute", f"moved to {target} result={result}")

        # Reflect (simple placeholder): every 5 steps write a reflection
        if int(time.time()) % 5 == 0:
            refl = f"Reflection at {time.ctime()}: battery {round(self.state.battery,1)}"
            self.state.memory_agent.add(refl, importance=2.0, memory_type="reflection")
            self._append_log("reflect", refl)

    def _append_log(self, event, detail):
        with open(self.log_file, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([time.time(), self.state.id, event, detail])
