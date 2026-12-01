"""Build the CSD lake: a curated, queryable dataset of simulated charge stability diagrams.

Layout on disk (raw data kept separate from the catalogue):

    data/csd_lake/
        shards/shard_00000.npz   raw sensor images, float16, shape (n, SCAN_RES, SCAN_RES)
        devices.parquet          one row per simulated device: parameters, target, split
        samples.parquet          one row per image: where it was taken, its label, its shard
        croissant.json           machine-readable description of the dataset

Splits are made per DEVICE, never per image, so no device seen in training
appears in validation or test.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .device import Device, sample_params

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
NEAR_TARGET_FRACTION = 0.5   # half the images are taken close to the target
NEAR_TARGET_SIGMA = 2.0      # within a Gaussian of this width (volts)

def assign_splits(n_devices: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly assign each device to train / val / test with the SPLITS proportions."""
    names = np.array(list(SPLITS))
    cut = np.cumsum([int(round(f * n_devices)) for f in SPLITS.values()])[:-1]
    order = rng.permutation(n_devices)
    split = np.empty(n_devices, dtype=object)
    for name, idx in zip(names, np.split(order, cut)):
        split[idx] = name
    return split

def sample_positions(device: Device, rng: np.random.Generator, n: int) -> np.ndarray:
    """Positions at which to measure: half uniform over the box, half near the target.

    Uniform positions teach the model where to go from far away; near-target positions
    cover the states a good agent actually visits at the end of an episode.
    """
    n_near = int(round(NEAR_TARGET_FRACTION * n))
    uniform = np.array([device.random_position(rng) for _ in range(n - n_near)])
    near = device.target + rng.normal(0.0, NEAR_TARGET_SIGMA, size=(n_near, 2))
    near = device.denormalise(device.normalise(near))     
    return np.vstack([uniform, near])

def build_lake(out_dir: str | Path, n_devices: int, samples_per_device: int,
               seed: int = 0, shard_size: int = 5000) -> None:
    """Simulate `n_devices` devices and measure `samples_per_device` CSDs on each."""
    out = Path(out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    splits = assign_splits(n_devices, rng)

    device_rows, sample_rows, buffer = [], [], []
    shard_id = 0

    def flush():
        nonlocal shard_id, buffer
        if buffer:
            np.savez_compressed(out / "shards" / f"shard_{shard_id:05d}.npz",
                                images=np.stack(buffer).astype(np.float16))
            shard_id, buffer = shard_id + 1, []

    for device_id in range(n_devices):
        device = Device(sample_params(rng))
        device_rows.append({
            "device_id": device_id, "split": splits[device_id], **device.params.to_dict(),
            "target_1": device.target[0], "target_2": device.target[1],
            "box_centre_1": device.box_centre[0], "box_centre_2": device.box_centre[1],
            **{f"virtual_{i}{j}": device.virtual_matrix[i, j] for i in range(2) for j in range(2)},
        })
        for v in sample_positions(device, rng, samples_per_device):
            u = device.normalise(v)
            delta = device.target - v
            n1, n2 = device.charge_state(v)
            sample_rows.append({
                "sample_id": len(sample_rows), "device_id": device_id,
                "split": splits[device_id], "shard": shard_id, "index_in_shard": len(buffer),
                "v_1": v[0], "v_2": v[1], "u_1": u[0], "u_2": u[1],
                "delta_1": delta[0], "delta_2": delta[1],
                "distance": float(np.linalg.norm(delta)), "n_1": n1, "n_2": n2,
            })
            buffer.append(device.measure_csd(v))
            if len(buffer) == shard_size:
                flush()
        if (device_id + 1) % 100 == 0:
            print(f"  {device_id + 1}/{n_devices} devices, {len(sample_rows)} images")
    flush()

    pd.DataFrame(device_rows).to_parquet(out / "devices.parquet", index=False)
    pd.DataFrame(sample_rows).to_parquet(out / "samples.parquet", index=False)
    write_croissant(out, n_devices, len(sample_rows), seed)
    print(f"done: {n_devices} devices, {len(sample_rows)} images, {shard_id} shards -> {out}")
    
def load_images(lake_dir: str | Path, samples: pd.DataFrame) -> np.ndarray:
    """Load the raw images for the given rows of samples.parquet, in the same order."""
    lake = Path(lake_dir)
    images = np.empty((len(samples), C.SCAN_RES, C.SCAN_RES), dtype=np.float32)
    for shard, group in samples.reset_index(drop=True).groupby("shard"):
        with np.load(lake / "shards" / f"shard_{shard:05d}.npz") as f:
            images[group.index.to_numpy()] = f["images"][group["index_in_shard"].to_numpy()]
    return images


def write_croissant(out: Path, n_devices: int, n_samples: int, seed: int) -> None:
    """Minimal Croissant (JSON-LD) description, in the spirit of the QEC model zoo."""
    field = lambda name, dtype, desc: {"@type": "cr:Field", "name": name,
                                       "dataType": dtype, "description": desc}
    meta = {
        "@context": {"@vocab": "https://schema.org/", "cr": "http://mlcommons.org/croissant/"},
        "@type": "Dataset",
        "name": "csd-lake",
        "description": ("Simulated charge stability diagrams of randomised double quantum dots "
                        "(QArray), labelled with the voltage step to the (1,1) charge state."),
        "version": "1.0.0",
        "license": "CC BY 4.0",
        "isBasedOn": "https://arxiv.org/abs/2607.09422",
        "cr:generation": {"simulator": "QArray", "seed": seed, "n_devices": n_devices,
                          "n_samples": n_samples, "splits": SPLITS,
                          "scan_width_volts": C.SCAN_WIDTH, "scan_resolution": C.SCAN_RES,
                          "parameter_ranges": C.PARAM_RANGES},
        "distribution": [
            {"@type": "cr:FileObject", "name": "samples.parquet", "encodingFormat": "application/x-parquet"},
            {"@type": "cr:FileObject", "name": "devices.parquet", "encodingFormat": "application/x-parquet"},
            {"@type": "cr:FileSet", "name": "shards", "includes": "shards/*.npz",
             "encodingFormat": "application/x-npz"},
        ],
        "recordSet": [{
            "@type": "cr:RecordSet", "name": "samples",
            "field": [
                field("sample_id", "Integer", "unique id of the image"),
                field("device_id", "Integer", "simulated device the image was measured on"),
                field("split", "Text", "train / val / test, assigned per device"),
                field("u_1", "Float", "normalised P1 position in the tuning box, [-1, 1]"),
                field("u_2", "Float", "normalised P2 position in the tuning box, [-1, 1]"),
                field("delta_1", "Float", "label: P1 step to the target, volts"),
                field("delta_2", "Float", "label: P2 step to the target, volts"),
                field("n_1", "Integer", "ground-truth electrons in dot 1 (simulation only)"),
                field("n_2", "Integer", "ground-truth electrons in dot 2 (simulation only)"),
            ],
        }],
    }
    (out / "croissant.json").write_text(json.dumps(meta, indent=2))