"""GRU student policy for teacher-student distillation (Stage 4).

The teacher is a SAC policy that sees the true simulator conditions (friction, delay,
sensor noise). The student sees only what a real car would (LiDAR, odometry, raceline
preview, its own past commands) and must infer the conditions from the history of
its observations. It is a small GRU trained with DAgger to copy the teacher's actions
(``scripts/distill_student.py``), following the privileged-teacher recipe of
Chen et al. (2019, "Learning by Cheating") and Lee et al. (2020, quadruped locomotion).

The class mimics the bits of the Stable-Baselines3 recurrent ``predict`` API that
``PolicyController`` uses, so the student runs through the same benchmark code.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn


class GRUStudent(nn.Module):
    is_recurrent = True

    def __init__(self, obs_dim: int, hidden: int = 128, mlp: int = 256):
        super().__init__()
        self.obs_dim, self.hidden = obs_dim, hidden
        self.encoder = nn.Sequential(nn.Linear(obs_dim, mlp), nn.ELU())
        self.gru = nn.GRU(mlp, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + mlp, mlp), nn.ELU(), nn.Linear(mlp, 2), nn.Tanh())

    def forward(self, obs: torch.Tensor, h: torch.Tensor | None = None):
        """obs: (B, T, obs_dim) -> actions (B, T, 2), final hidden state (1, B, hidden)."""
        z = self.encoder(obs)
        out, h = self.gru(z, h)
        return self.head(torch.cat([out, z], dim=-1)), h

    # ------------------------------------------------------------- SB3-like API
    @torch.no_grad()
    def predict(self, obs: np.ndarray, state=None, episode_start=None, deterministic: bool = True):
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        if state is not None and episode_start is not None:
            mask = torch.as_tensor(~np.asarray(episode_start), dtype=torch.float32).view(1, -1, 1)
            state = state * mask
        act, h = self(obs_t[:, None, :], state)
        return act[:, 0].numpy(), h

    def save(self, path: str | pathlib.Path) -> None:
        torch.save({"obs_dim": self.obs_dim, "hidden": self.hidden, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | pathlib.Path, device: str = "cpu") -> GRUStudent:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        m = cls(ckpt["obs_dim"], ckpt["hidden"])
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m
