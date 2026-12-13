import os
import sys
import json
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT

# Look at the last run directory under runs/
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
subdirs = sorted([d for d in os.listdir(RUNS_DIR) if d.startswith("weak_sup")])
if not subdirs:
    print("No weak supervision runs found.")
    sys.exit(0)
    
last_run = subdirs[-1]
metrics_path = os.path.join(RUNS_DIR, last_run, "metrics.json")
print(f"Inspecting run: {last_run}")
if os.path.exists(metrics_path):
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    print(f"CAGE Unlabelled Accuracy in metrics: {metrics.get('cage_unlabelled_accuracy')}")
    print(f"Final Test Accuracy: {metrics.get('final_test_accuracy')}")
