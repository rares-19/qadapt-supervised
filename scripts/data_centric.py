"""Data-centric experiment: widen the cross-talk range of the training lake to 0.3-0.9
and retrain the supervised model, then re-evaluate it on the same test and OOD devices.

Usage (from the project root):
    python scripts/data_centric.py
"""
import pandas as pd

from qdtune import config as C
from qdtune import lake
from qdtune.evaluate import evaluate, load_models, ood_devices, summarise, test_devices
from qdtune.train_supervised import train

if __name__ == "__main__":
    C.PARAM_RANGES["cross_talk"] = (0.3, 0.9)          # wider training distribution
    lake.build_lake("data/csd_lake_wide", n_devices=1500, samples_per_device=20, seed=1)
    print(train("data/csd_lake_wide", "results/wide", epochs=12))

    models = {"supervised": load_models("results/wide")["supervised"]}
    episodes = pd.concat([
        evaluate(test_devices("data/csd_lake"), models, label="test", baselines=False),
        evaluate(ood_devices(100), models, label="ood_cross_talk_0.7-0.9", baselines=False),
    ])
    episodes["method"] = "supervised_wide_data"
    episodes.to_parquet("results/episodes_wide.parquet", index=False)
    print(summarise(episodes).round(2).to_string())