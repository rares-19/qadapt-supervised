"""Closed-loop evaluation: every method tunes the same unseen devices from the same starts.

Cost is counted in CSD scans, the experimental bottleneck. Each learned policy spends one
scan per step; Nelder-Mead and random search spend one scan per evaluated point and are
given the distance to the target as their objective (an oracle a real lab does not have,
as for the classical baselines of the paper).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from . import config as C
from .device import Device, DeviceParams, preprocess, sample_params
from .models import ActorCritic, StepRegressor
from .ppo import agent_inputs, unit_diagonal

BUDGET = 30                                              # CSD scans per episode
RADII = [r * 2 * C.BOX_HALF_WIDTH for r in C.CONVERGENCE_RADII]   # 0.4, 1.0, 2.0 V


# methods: each returns the distance to the target after every scan
def run_supervised(model: StepRegressor, device: Device, v: np.ndarray) -> list[float]:
    distances = []
    for _ in range(BUDGET):
        x = torch.from_numpy(preprocess(device.measure_csd(v)))[None]
        u = torch.from_numpy(device.normalise(v).astype(np.float32))[None]
        with torch.no_grad():
            step = model(x, u)[0].numpy()
        v = device.denormalise(device.normalise(v) + step)
        distances.append(device.distance_to_target(v))
    return distances


def run_ppo(model: ActorCritic, mode: str, device: Device, v: np.ndarray) -> list[float]:
    basis = np.eye(2) if mode == "physical" else unit_diagonal(device.virtual_matrix)
    distances = []
    for _ in range(BUDGET):
        image = preprocess(device.measure_csd(v))[None]
        x, u = agent_inputs(image, device.normalise(v)[None])
        with torch.no_grad():
            mean, _, _ = model(x, u)                  # deterministic: the policy mean
        step = basis @ mean.numpy() * C.BOX_HALF_WIDTH
        v = device.denormalise(device.normalise(v + step))
        distances.append(device.distance_to_target(v))
    return distances


def run_nelder_mead(device: Device, v: np.ndarray) -> list[float]:
    distances = []

    def objective(point):
        device.measure_csd(point)                     # pay for the measurement
        d = device.distance_to_target(device.denormalise(device.normalise(point)))
        distances.append(min(d, distances[-1]) if distances else d)   # best so far
        return d

    minimize(objective, v, method="Nelder-Mead",
             options={"maxfev": BUDGET, "initial_simplex": [v, v + [2.0, 0], v + [0, 2.0]]})
    return (distances + [distances[-1]] * BUDGET)[:BUDGET]


def run_random_search(device: Device, v: np.ndarray, rng: np.random.Generator) -> list[float]:
    best, distances = device.distance_to_target(v), []
    for _ in range(BUDGET):
        point = device.random_position(rng)
        device.measure_csd(point)
        best = min(best, device.distance_to_target(point))
        distances.append(best)
    return distances


# evaluation loop 
def load_models(results_dir: str | Path) -> dict:
    results = Path(results_dir)
    supervised = StepRegressor()
    supervised.load_state_dict(torch.load(results / "supervised.pt"))
    methods = {"supervised": supervised.eval()}
    for mode in ("physical", "virtual"):
        path = results / f"ppo_{mode}.pt"
        if path.exists():
            model = ActorCritic()
            model.load_state_dict(torch.load(path))
            methods[f"ppo_{mode}"] = model.eval()
    return methods


def evaluate(device_params: list[DeviceParams], models: dict, seed: int = 1,
             label: str = "test", baselines: bool = True) -> pd.DataFrame:
    """One episode per device and method, all methods from the same start point."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, params in enumerate(device_params):
        start = Device(params).random_position(rng)
        runs = {"supervised": lambda d: run_supervised(models["supervised"], d, start.copy())}
        if baselines:
            runs["nelder_mead"] = lambda d: run_nelder_mead(d, start.copy())
            runs["random_search"] = lambda d: run_random_search(d, start.copy(),
                                                                np.random.default_rng(k))
        for mode in ("physical", "virtual"):
            if f"ppo_{mode}" in models:
                runs[f"ppo_{mode}"] = (lambda d, m=mode:
                                       run_ppo(models[f"ppo_{m}"], m, d, start.copy()))
        for method, run in runs.items():
            device = Device(params)                   # fresh device: scan counter at 0
            distances = np.array(run(device))
            row = {"set": label, "device": k, "method": method,
                   "start_distance": device.distance_to_target(start),
                   "final_distance": distances[-1]}
            for r in RADII:
                hit = np.flatnonzero(distances < r)
                row[f"scans_to_{r:.1f}V"] = int(hit[0]) + 1 if len(hit) else np.nan
            rows.append(row)
        if (k + 1) % 25 == 0:
            print(f"  {label}: {k + 1}/{len(device_params)} devices")
    return pd.DataFrame(rows)


def summarise(episodes: pd.DataFrame) -> pd.DataFrame:
    """Success rate and median scans to success per method, as in Table 1 of the paper."""
    table = {}
    for (label, method), g in episodes.groupby(["set", "method"]):
        row = {}
        for r in RADII:
            col = g[f"scans_to_{r:.1f}V"]
            row[f"success@{r:.1f}V"] = col.notna().mean()
            row[f"median_scans@{r:.1f}V"] = col.median()
        row["median_final_distance_V"] = g["final_distance"].median()
        table[(label, method)] = row
    return pd.DataFrame(table).T


def test_devices(lake_dir: str | Path) -> list[DeviceParams]:
    devices = pd.read_parquet(Path(lake_dir) / "devices.parquet")
    fields = list(DeviceParams.__dataclass_fields__)
    return [DeviceParams(**{k: row[k] for k in fields})
            for _, row in devices[devices["split"] == "test"].iterrows()]


def ood_devices(n: int, cross_talk=(0.7, 0.9), seed: int = 123) -> list[DeviceParams]:
    """Out-of-distribution devices: cross-talk stronger than anything seen in training."""
    rng = np.random.default_rng(seed)
    ranges = {**C.PARAM_RANGES, "cross_talk": cross_talk}
    return [sample_params(rng, ranges) for _ in range(n)]