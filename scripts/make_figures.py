"""Make every figure of the report into results/figures/.

Usage (from the project root, after training and evaluation):
    python scripts/make_figures.py
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from qdtune import config as C
from qdtune.device import Device, preprocess
from qdtune.evaluate import load_models, summarise, test_devices
from qdtune.ppo import agent_inputs, unit_diagonal

OUT = Path("results/figures")
COLOURS = {"supervised": "#257de0", "ppo_physical": "#f47230", "ppo_virtual": "#00b894",
           "nelder_mead": "#666666", "random_search": "#b3b3b3",
           "supervised_wide_data": "#1b5fae"}
NAMES = {"supervised": "Supervised CNN", "ppo_physical": "PPO, physical gates",
         "ppo_virtual": "PPO, virtual gates (oracle)", "nelder_mead": "Nelder-Mead (oracle objective)",
         "random_search": "Random search", "supervised_wide_data": "Supervised, wider training data"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#333333",
                     "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 130})


def gradient_map(device: Device, centre, half: float, res: int, virtual: bool = False):
    """Large |gradient| CSD around `centre`, in physical or (true) virtual plunger axes."""
    model = device._model
    old = np.array(model.gate_voltage_composer.virtual_gate_matrix)
    full = np.asarray(model.compute_optimal_virtual_gate_matrix())
    model.gate_voltage_composer.virtual_gate_matrix = full if virtual else old
    grid = model.gate_voltage_composer.do2d("vP1", -half, half, res, "vP2", -half, half, res)
    z, _ = model.charge_sensor_open(grid + device._full_voltage(centre))
    model.gate_voltage_composer.virtual_gate_matrix = old
    g = np.hypot(*np.gradient(z[..., 0]))
    return g / np.percentile(g, 99.5)


def fig_csd(device: Device):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, virtual, title in [(axes[0], False, "Physical plungers (cross-talk)"),
                               (axes[1], True, "Virtual plungers (true matrix)")]:
        ax.imshow(gradient_map(device, device.target, 3.0, 160, virtual), origin="lower",
                  extent=[-3, 3, -3, 3], cmap="magma", vmax=1)
        ax.plot(0, 0, marker="*", ms=13, color="#00b894", mec="white")
        ax.set_title(title, loc="left")
        ax.set_xlabel("vP1 offset" if virtual else "P1 - P1* (V)")
        ax.set_ylabel("vP2 offset" if virtual else "P2 - P2* (V)")
    fig.tight_layout()
    fig.savefig(OUT / "01_csd_physical_vs_virtual.png")


def fig_lake():
    states = duckdb.sql("""
        SELECT '(' || n_1 || ',' || n_2 || ')' AS state, count(*) AS images
        FROM 'data/csd_lake/samples.parquet' GROUP BY n_1, n_2 ORDER BY images DESC LIMIT 8
    """).df()
    dist = duckdb.sql("SELECT distance FROM 'data/csd_lake/samples.parquet'").df()["distance"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    ax = axes[0]
    ax.barh(states["state"][::-1], states["images"][::-1], color=COLOURS["supervised"], height=0.7)
    for y, v in enumerate(states["images"][::-1]):
        ax.text(v, y, f" {v:,}", va="center", fontsize=8, color="#333333")
    ax.set_title("Most frequent charge states in the lake", loc="left")
    ax.set_xlabel("images")
    ax = axes[1]
    ax.hist(dist, bins=40, color=COLOURS["supervised"], edgecolor="white", linewidth=0.8)
    ax.set_title("Distance to target at measurement", loc="left")
    ax.set_xlabel("volts")
    ax.set_ylabel("images")
    fig.tight_layout()
    fig.savefig(OUT / "02_lake_overview.png")


def fig_results(summary: pd.DataFrame, wide: pd.DataFrame | None):
    order = ["supervised", "ppo_physical", "ppo_virtual", "nelder_mead", "random_search"]
    sets = [("test", "Unseen test devices\n(cross-talk 0.3-0.7, as in training)"),
            ("ood_cross_talk_0.7-0.9", "Out-of-distribution devices\n(cross-talk 0.7-0.9)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (label, title) in zip(axes, sets):
        rows = [(m, summary.loc[(label, m)]) for m in order]
        if wide is not None and label in wide.index.get_level_values(0):
            rows.insert(1, ("supervised_wide_data", wide.loc[(label, "supervised_wide_data")]))
        names = [NAMES[m] for m, _ in rows][::-1]
        vals = [r["success@0.4V"] * 100 for _, r in rows][::-1]
        scans = [r["median_scans@0.4V"] for _, r in rows][::-1]
        ax.barh(names, vals, color=[COLOURS[m] for m, _ in rows][::-1], height=0.7)
        for y, (v, s) in enumerate(zip(vals, scans)):
            note = f" {v:.0f}%" + (f"  ·  {s:.0f} scans" if not np.isnan(s) else "")
            ax.text(v, y, note, va="center", fontsize=8, color="#333333")
        ax.set_xlim(0, 125)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(title, loc="left")
        ax.set_xlabel("episodes reaching 0.4 V of the target (%)")
    fig.tight_layout()
    fig.savefig(OUT / "03_main_results.png")


def trajectory(device: Device, start, method: str, model, steps: int = 6):
    v, path = start.copy(), [start.copy()]
    basis = unit_diagonal(device.virtual_matrix) if method == "ppo_virtual" else np.eye(2)
    for _ in range(steps):
        img = preprocess(device.measure_csd(v))
        with torch.no_grad():
            if method == "supervised":
                step = model(torch.from_numpy(img)[None],
                             torch.from_numpy(device.normalise(v).astype(np.float32))[None])[0].numpy()
                v = device.denormalise(device.normalise(v) + step)
            else:
                x, u = agent_inputs(img[None], device.normalise(v)[None])
                v = device.denormalise(device.normalise(v + basis @ model(x, u)[0].numpy()
                                                        * C.BOX_HALF_WIDTH))
        path.append(v.copy())
    return np.array(path)


def fig_trajectories(params, models):
    device = Device(params)
    start = device.target + np.array([4.5, -4.0])
    half = 6.0
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.imshow(gradient_map(device, device.target, half, 220), origin="lower",
              extent=[-half, half, -half, half], cmap="Greys", vmax=1)
    for method in ("supervised", "ppo_physical", "ppo_virtual"):
        path = trajectory(Device(params), start, method, models[method]) - device.target
        ax.plot(path[:, 0], path[:, 1], "-o", color=COLOURS[method], lw=2, ms=5,
                mec="white", mew=1, label=NAMES[method])
    ax.plot(*(start - device.target), "s", color="#333333", ms=7, label="start")
    ax.plot(0, 0, "*", color="#333333", ms=14, mec="white", label="target (1,1)")
    ax.set_xlim(-half, half); ax.set_ylim(-half, half)
    ax.set_xlabel("P1 - P1* (V)"); ax.set_ylabel("P2 - P2* (V)")
    ax.set_title("Tuning an unseen device, one CSD scan per step", loc="left")
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "04_trajectories.png")


def fig_learning_curve(curve: pd.DataFrame, supervised_scans: int, supervised_success: float):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for method in ("ppo_physical", "ppo_virtual"):
        c = curve[curve["method"] == method].sort_values("train_scans")
        ax.plot(c["train_scans"] / 1000, c["success@0.4V"] * 100, "-o", color=COLOURS[method],
                lw=2, ms=6, mec="white", label=NAMES[method])
    ax.plot(supervised_scans / 1000, supervised_success * 100, "D", color=COLOURS["supervised"],
            ms=9, mec="white", label=NAMES["supervised"] + " (whole lake)")
    ax.set_xlabel("simulated CSD scans used for training (thousands)")
    ax.set_ylabel("episodes reaching 0.4 V (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_title("Data efficiency: success vs. training scans", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "05_learning_curve.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv("results/summary.csv", index_col=[0, 1])
    wide = None
    if Path("results/episodes_wide.parquet").exists():
        wide = summarise(pd.read_parquet("results/episodes_wide.parquet"))
    models = load_models("results")
    params = test_devices("data/csd_lake")[3]

    fig_csd(Device(params))
    fig_lake()
    fig_results(summary, wide)
    fig_trajectories(params, models)
    if Path("results/learning_curve.csv").exists():
        n_scans = duckdb.sql("SELECT count(*) FROM 'data/csd_lake/samples.parquet' "
                             "WHERE split = 'train'").fetchall()[0][0]
        fig_learning_curve(pd.read_csv("results/learning_curve.csv"), n_scans,
                           summary.loc[("test", "supervised"), "success@0.4V"])
    print("figures written to", OUT)