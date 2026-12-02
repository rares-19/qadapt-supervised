"""Train the PPO agents (gamma = 0), with physical and with oracle-virtual gates.

Usage (from the project root):
    python scripts/train_ppo.py physical
    python scripts/train_ppo.py virtual
"""
import sys

from qdtune.ppo import train

if __name__ == "__main__":
    mode = sys.argv[1]
    print(train("data/csd_lake", "results", mode=mode, iterations=400))