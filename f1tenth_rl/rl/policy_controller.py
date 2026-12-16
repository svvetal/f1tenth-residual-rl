"""Wrap a trained Stable-Baselines3 policy as a ``Controller``.

This lets learned policies run through exactly the same benchmark protocol
(``evaluation.evaluate``) as Pure Pursuit and MPC, so the lap times are directly
comparable with the Stage 1 table.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from ..controllers.base import Controller
from ..sim import Conditions, VehicleState
from ..track import Track
from .features import FeatureBuilder, FeatureConfig


class PolicyController(Controller):
    def __init__(self, model, feature_cfg: FeatureConfig, name: str = "rl_policy", deterministic: bool = True):
        self.model = model
        self.features = FeatureBuilder(feature_cfg)
        self.residual = feature_cfg.mode == "residual"
        self.base = feature_cfg.make_base() if self.residual else None
        self.name = name
        self.deterministic = deterministic
        self._prev_cmd = (0.0, 0.0)
        self.conditions = Conditions()  # privileged (teacher) policies read this; set it to the true conditions
        self._recurrent = getattr(model, "is_recurrent", False) or model.__class__.__name__ == "RecurrentPPO"
        self._lstm_state = None
        self._episode_start = np.ones((1,), dtype=bool)

    @classmethod
    def load(cls, run_dir: str | pathlib.Path, checkpoint: str = "best_model.zip", **kw) -> PolicyController:
        """Load ``run_dir/<checkpoint>`` together with the feature config saved next to it."""
        from stable_baselines3 import PPO, SAC

        run_dir = pathlib.Path(run_dir)
        meta = json.loads((run_dir / "config.json").read_text())
        algos = {"sac": SAC, "ppo": PPO}
        if meta["algo"] == "rppo":
            from sb3_contrib import RecurrentPPO

            algos["rppo"] = RecurrentPPO
        if meta["algo"] == "student":
            from .student import GRUStudent

            model = GRUStudent.load(run_dir / checkpoint.replace(".zip", ".pt"))
        else:
            model = algos[meta["algo"]].load(run_dir / checkpoint, device="cpu")
        fc = meta["features"]
        fc["preview_s"] = tuple(fc["preview_s"])
        return cls(model, FeatureConfig(**fc), name=kw.pop("name", meta.get("name", run_dir.name)), **kw)

    def reset(self, track: Track) -> None:
        self.features.reset(track)
        if self.base is not None:
            self.base.reset(track)
        self._prev_cmd = (0.0, 0.0)
        self._lstm_state = None
        self._episode_start = np.ones((1,), dtype=bool)

    def act(self, state: VehicleState) -> tuple[float, float]:
        base_cmd = self.base.act(state) if self.residual else None
        obs = self.features.observe(state, base_cmd, self._prev_cmd, self.conditions)
        if self._recurrent:
            action, self._lstm_state = self.model.predict(obs[None, :].astype(np.float32), state=self._lstm_state,
                                                          episode_start=self._episode_start,
                                                          deterministic=self.deterministic)
            self._episode_start = np.zeros((1,), dtype=bool)
        else:
            action, _ = self.model.predict(obs[None, :].astype(np.float32), deterministic=self.deterministic)
        cmd = self.features.command(action[0], base_cmd)
        self._prev_cmd = cmd
        return cmd
