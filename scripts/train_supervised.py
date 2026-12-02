"""Train the supervised baseline.

Usage (from the project root):
    python scripts/train_supervised.py
"""
from qdtune.train_supervised import train

if __name__ == "__main__":
    print(train("data/csd_lake", "results", epochs=12))