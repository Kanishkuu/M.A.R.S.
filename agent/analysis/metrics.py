# agent/analysis/metrics.py
import numpy as np


class MetricsTracker:
    def __init__(self):
        self.episode_rewards = []
        self.crashes = 0
        self.steps = 0
        self.battery_used = []

    def update(self, reward, outcome, drone_state):
        self.episode_rewards.append(reward)
        self.steps += 1
        self.battery_used.append(drone_state.battery)

        if outcome.get("crash", False):
            self.crashes += 1

    def summary(self):
        return {
            "avg_reward": np.mean(self.episode_rewards),
            "crash_rate": self.crashes / max(1, self.steps),
            "avg_battery": np.mean(self.battery_used),
            "steps": self.steps
        }
