"""Generate the full CSD lake used for training and evaluation.

Usage (from the project root):
    python scripts/build_lake.py
"""
from qdtune.lake import build_lake

if __name__ == "__main__":
    build_lake("data/csd_lake", n_devices=1500, samples_per_device=20, seed=0)