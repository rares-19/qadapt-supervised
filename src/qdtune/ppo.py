"""PPO with discount factor 0 (contextual bandit), as in QADAPT, on the double dot.

Two plunger agents share one ActorCritic network. Each step:
  1. every environment measures one CSD at its current voltages (1 scan);
  2. agent i outputs a step a_i for its own gate (agent 2 sees the transposed image);
  3. the steps are applied either directly to the physical plungers ("physical") or in the
     virtual-gate basis given by the true cross-capacitance matrix ("virtual", oracle);
  4. agent i is rewarded by how close ITS coordinate is to the target (in the same basis).
With gamma = 0 the advantage is simply A = r - V(o) (paper, Eq. 2).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from .device import Device, DeviceParams, preprocess
from .models import ActorCritic

MAX_EPISODE_STEPS = 10
SUCCESS_RADIUS = 0.4          # volts, per coordinate: an episode ends early once reached


def reward(coordinate_error: np.ndarray) -> np.ndarray:
    """Per-agent reward in [0, 1]: 1 at the target, 0.5 at 1 V away."""
    return 1.0 / (1.0 + coordinate_error ** 2)


def unit_diagonal(matrix: np.ndarray) -> np.ndarray:
    """Scale the columns of a virtual-gate matrix so a unit virtual step ~ a unit physical step."""
    return matrix / np.diag(matrix)[None, :]


def agent_inputs(images: np.ndarray, positions: np.ndarray):
    """Batch of observations for both agents: agent 1 as is, agent 2 transposed/swapped."""
    x = torch.from_numpy(images)
    u = torch.from_numpy(positions.astype(np.float32))
    return torch.cat([x, x.transpose(2, 3)]), torch.cat([u, u.flip(1)])


class TuningEnvs:
    """A batch of independent double-dot environments drawn from a list of devices."""

    def __init__(self, device_params: list[DeviceParams], n_envs: int, mode: str, seed: int = 0):
        assert mode in ("physical", "virtual")
        self.params, self.mode = device_params, mode
        self.rng = np.random.default_rng(seed)
        self.devices = [None] * n_envs
        self.v = np.zeros((n_envs, 2))
        self.t = np.zeros(n_envs, dtype=int)
        self.scans = 0
        for i in range(n_envs):
            self._reset(i)

    def _reset(self, i: int):
        p = self.params[self.rng.integers(len(self.params))]
        self.devices[i] = Device(p)
        self.v[i] = self.devices[i].random_position(self.rng)
        self.t[i] = 0

    def _basis(self, i: int) -> np.ndarray:
        """Matrix mapping a step in the agents' basis to a physical step."""
        if self.mode == "physical":
            return np.eye(2)
        return unit_diagonal(self.devices[i].virtual_matrix)

    def observe(self):
        images = np.stack([preprocess(d.measure_csd(v)) for d, v in zip(self.devices, self.v)])
        positions = np.stack([d.normalise(v) for d, v in zip(self.devices, self.v)])
        self.scans += len(self.devices)
        return images, positions

    def step(self, actions: np.ndarray) -> np.ndarray:
        """actions: (n_envs, 2) steps in box units, in the agents' basis. Returns (n_envs, 2) rewards."""
        rewards = np.zeros_like(actions)
        for i, d in enumerate(self.devices):
            basis = self._basis(i)
            physical_step = basis @ actions[i] * C.BOX_HALF_WIDTH
            self.v[i] = d.denormalise(d.normalise(self.v[i] + physical_step))
            error = np.linalg.solve(basis, self.v[i] - d.target)   # error in the agents' basis
            rewards[i] = reward(np.abs(error))
            self.t[i] += 1
            if np.all(np.abs(error) < SUCCESS_RADIUS) or self.t[i] >= MAX_EPISODE_STEPS:
                self._reset(i)
        return rewards
    
def train(lake_dir: str | Path, out_dir: str | Path, mode: str, iterations: int = 150,
          n_envs: int = 16, rollout_steps: int = 16, epochs: int = 4, minibatch: int = 256,
          lr: float = 3e-4, clip: float = 0.2, checkpoint_every: int = 50,
          seed: int = 0) -> dict:
    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    devices = pd.read_parquet(Path(lake_dir) / "devices.parquet")
    fields = list(DeviceParams.__dataclass_fields__)
    train_params = [DeviceParams(**{k: row[k] for k in fields})
                    for _, row in devices[devices["split"] == "train"].iterrows()]

    envs = TuningEnvs(train_params, n_envs, mode, seed)
    model = ActorCritic()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    history, start = [], time.time()

    for it in range(1, iterations + 1):
        # collect experience with the current policy
        batch = {"x": [], "u": [], "a": [], "logp": [], "r": []}
        for _ in range(rollout_steps):
            images, positions = envs.observe()
            x, u = agent_inputs(images, positions)
            with torch.no_grad():
                mean, std, _ = model(x, u)
                dist = torch.distributions.Normal(mean, std)
                a = dist.sample()
                logp = dist.log_prob(a)
            actions = torch.stack(a.split(n_envs), dim=1).numpy()       # (n_envs, 2)
            r = envs.step(actions)
            batch["x"].append(x); batch["u"].append(u); batch["a"].append(a)
            batch["logp"].append(logp)
            batch["r"].append(torch.from_numpy(np.concatenate([r[:, 0], r[:, 1]]).astype(np.float32)))
        x, u, a, logp_old, r = (torch.cat(batch[k]) for k in ("x", "u", "a", "logp", "r"))

        # PPO update; gamma = 0 so the return is just the immediate reward
        for _ in range(epochs):
            for idx in torch.randperm(len(r)).split(minibatch):
                mean, std, value = model(x[idx], u[idx])
                dist = torch.distributions.Normal(mean, std)
                advantage = r[idx] - value.detach()
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                ratio = (dist.log_prob(a[idx]) - logp_old[idx]).exp()
                policy_loss = -torch.min(ratio * advantage,
                                         ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
                value_loss = (value - r[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

        history.append({"iteration": it, "mean_reward": r.mean().item(),
                        "std": model.log_std.exp().item(), "scans": envs.scans,
                        "seconds": time.time() - start})
        if it % 10 == 0:
            print(f"iter {it:4d}  mean reward {r.mean().item():.3f}  "
                  f"std {model.log_std.exp().item():.3f}  scans {envs.scans}", flush=True)
        if it % checkpoint_every == 0:
            torch.save(model.state_dict(), out / f"ppo_{mode}_it{it:04d}.pt")
            torch.save(model.state_dict(), out / f"ppo_{mode}.pt")      # latest

    (out / f"ppo_{mode}_history.json").write_text(json.dumps(history, indent=2))
    return {"train_seconds": time.time() - start, "train_scans": envs.scans}