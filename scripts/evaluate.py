"""Closed-loop evaluation of all methods; writes per-episode results and summary tables.

Usage (from the project root):
    python scripts/evaluate.py
"""
import pandas as pd

from qdtune.evaluate import evaluate, load_models, ood_devices, summarise, test_devices

if __name__ == "__main__":
    models = load_models("results")
    episodes = pd.concat([
        evaluate(test_devices("data/csd_lake"), models, label="test"),
        evaluate(ood_devices(100), models, label="ood_cross_talk_0.7-0.9"),
    ])
    episodes.to_parquet("results/episodes.parquet", index=False)
    summary = summarise(episodes)
    summary.to_csv("results/summary.csv")
    print(summary.round(2).to_string())