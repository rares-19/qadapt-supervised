"""Train the supervised baseline on the CSD lake: image + position -> step to the target."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config as C
from .device import preprocess
from .lake import load_images
from .models import StepRegressor


def load_split(lake_dir: str | Path, split: str):
    """Tensors (images, positions, targets) for one split of the lake."""
    samples = pd.read_parquet(Path(lake_dir) / "samples.parquet")
    samples = samples[samples["split"] == split].reset_index(drop=True)
    images = np.stack([preprocess(z) for z in load_images(lake_dir, samples)])
    positions = samples[["u_1", "u_2"]].to_numpy(np.float32).copy()
    steps = samples[["delta_1", "delta_2"]].to_numpy(np.float32).copy() / C.BOX_HALF_WIDTH
    return torch.from_numpy(images), torch.from_numpy(positions), torch.from_numpy(steps)


def swap_dots(images, positions, steps):
    """Symmetry augmentation: relabel dot 1 <-> dot 2 (transpose image, swap coordinates).

    Device parameters are sampled symmetrically for both dots, so the swapped sample
    is an equally valid device. Image axes are (P2 rows, P1 columns).
    """
    return images.transpose(2, 3), positions.flip(1), steps.flip(1)


def train(lake_dir: str | Path, out_dir: str | Path, epochs: int = 15, batch_size: int = 256,
          lr: float = 1e-3, augment: bool = True, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    x_tr, u_tr, y_tr = load_split(lake_dir, "train")
    x_va, u_va, y_va = load_split(lake_dir, "val")
    if augment:
        xs, us, ys = swap_dots(x_tr, u_tr, y_tr)
        x_tr, u_tr, y_tr = torch.cat([x_tr, xs]), torch.cat([u_tr, us]), torch.cat([y_tr, ys])
    print(f"train {len(x_tr)} samples, val {len(x_va)} samples")

    model = StepRegressor()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history, best_val = [], float("inf")
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_tr))
        train_loss = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = loss_fn(model(x_tr[idx], u_tr[idx]), y_tr[idx])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            train_loss += loss.item() * len(idx)
        train_loss /= len(x_tr)

        model.eval()
        with torch.no_grad():
            pred = model(x_va, u_va)
            val_loss = loss_fn(pred, y_va).item()
            val_err_volts = ((pred - y_va).norm(dim=1) * C.BOX_HALF_WIDTH).median().item()
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss,
                        "val_median_error_volts": val_err_volts, "seconds": time.time() - start})
        print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"median error {val_err_volts:.2f} V")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out / "supervised.pt")

    (out / "supervised_history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_mse": best_val, "train_seconds": time.time() - start}