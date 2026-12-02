"""PPO learning curve: success rate of each saved checkpoint vs. training scans used.

Usage (from the project root):
    python scripts/learning_curve.py
"""
from pathlib import Path

import pandas as pd
import torch

from qdtune.evaluate import RADII, evaluate, load_models, test_devices
from qdtune.models import ActorCritic

if __name__ == "__main__":
    devices = test_devices("data/csd_lake")[:60]
    supervised = load_models("results")["supervised"]
    rows = []
    for path in sorted(Path("results").glob("ppo_*_it*.pt")):
        mode, it = path.stem.split("_")[1], int(path.stem.split("_it")[1])
        model = ActorCritic()
        model.load_state_dict(torch.load(path))
        eps = evaluate(devices, {"supervised": supervised, f"ppo_{mode}": model.eval()},
                       baselines=False)
        eps = eps[eps["method"] == f"ppo_{mode}"]
        rows.append({"method": f"ppo_{mode}", "iteration": it, "train_scans": it * 256,
                     **{f"success@{r:.1f}V": eps[f"scans_to_{r:.1f}V"].notna().mean() for r in RADII},
                     "median_final_distance_V": eps["final_distance"].median()})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/learning_curve.csv", index=False)