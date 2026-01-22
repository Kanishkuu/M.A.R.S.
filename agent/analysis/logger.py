# agent/analysis/logger.py
import json
import os
from datetime import datetime


class Logger:
    def __init__(self, path="logs"):
        os.makedirs(path, exist_ok=True)  # <-- THIS IS THE FIX

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = path
        self.file = open(f"{path}/run_{ts}.jsonl", "w")

    def log(self, data):
        self.file.write(json.dumps(data) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()
