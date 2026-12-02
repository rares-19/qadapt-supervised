"""Neural networks shared by the supervised baseline and the PPO agent.

Both methods use the SAME encoder, so any difference in results comes from how the
network is trained (labels vs. rewards), not from its architecture.
"""
import torch
from torch import nn

from . import config as C


class Encoder(nn.Module):
    """CSD image (2 x 32 x 32) + normalised position (2) -> feature vector."""

    def __init__(self, features: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 -> 8
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8 -> 4
            nn.Flatten(),
        )
        conv_out = 64 * (C.SCAN_RES // 8) ** 2
        self.mlp = nn.Sequential(
            nn.Linear(conv_out + 2, 256), nn.ReLU(),
            nn.Linear(256, features), nn.ReLU(),
        )

    def forward(self, image: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([self.conv(image), position], dim=1))


class StepRegressor(nn.Module):
    """Supervised model: predicts the step to the target, in box units (delta / BOX_HALF_WIDTH)."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Linear(128, 2)

    def forward(self, image: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(image, position))


class ActorCritic(nn.Module):
    """PPO model for ONE plunger agent: Gaussian policy over its own step + value V(o).

    The same network is shared by both plunger agents (parameter sharing, as in QADAPT);
    agent 2 sees the transposed image and swapped position, so "own gate" is always axis 1.
    """

    def __init__(self, init_log_std: float = -1.5):
        super().__init__()
        self.encoder = Encoder()
        self.mean_head = nn.Linear(128, 1)
        self.value_head = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.tensor(init_log_std))

    def forward(self, image: torch.Tensor, position: torch.Tensor):
        h = self.encoder(image, position)
        mean = self.mean_head(h).squeeze(1)
        return mean, self.log_std.exp().expand_as(mean), self.value_head(h).squeeze(1)