"""Observation and action spaces shared by the training env and the evaluation controller.

Two modes:

* ``residual``: the policy outputs a bounded correction ``(d_steer, d_speed)`` that is
  added to the Pure Pursuit command. It sees LiDAR, odometry, its tracking error to the
  raceline, a preview of the raceline curvature and speed ahead, the base command and
  its own previous command.
* ``e2e``: the policy outputs the full ``(steer, speed)`` command and sees only LiDAR,
  odometry and its previous command (no raceline, no base controller). This is the
  end-to-end reference.

Everything here is a pure function of ``VehicleState`` plus the track, so the same
code builds observations in the gym env and in ``PolicyController`` at test time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim import VehicleState
from ..track import Track, wrap_angle

MAX_STEER = 0.4  # rad, Pure Pursuit / vehicle steering limit used for normalisation
V_NORM = 8.0  # m/s, top raceline speed


@dataclass
class FeatureConfig:
    mode: str = "residual"  # "residual" | "e2e"
    lidar_beams: int = 54  # 1080 gym beams min-pooled down to this many
    lidar_range: float = 10.0  # m, clip
    preview_s: tuple = (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0)  # m ahead on the raceline
    # residual action bounds
    d_steer_max: float = 0.10  # rad
    d_speed_max: float = 2.0  # m/s ("add" speed residual)
    # "add": speed = base + d_speed_max * a. "scale": speed = base * exp(speed_log_range * a), i.e.
    # 0.64x to 1.57x of the base for 0.45: enough to slow down for low grip, where +-2 m/s is not.
    speed_residual: str = "add"
    speed_log_range: float = 0.45
    # e2e action bounds
    e2e_speed_min: float = 1.0
    e2e_speed_max: float = 8.0
    history: int = 1  # Stage 4: stack this many past frames (1 = memoryless)
    privileged: bool = False  # Stage 4 teacher: append the true simulator conditions
    speed_cap: float = 8.0  # m/s, same top speed as the raceline planner and the benchmark
    # base Pure Pursuit speed knobs (1.0 / 1.5 = Stage 1; 2.0 / 1.5 = tuned, see scripts/tune_pure_pursuit.py)
    base_speed_scale: float = 1.0
    base_friction_limit: float = 1.5

    def make_base(self):
        from ..controllers.pure_pursuit import PurePursuit, PurePursuitConfig

        return PurePursuit(PurePursuitConfig(speed_scale=self.base_speed_scale,
                                             friction_limit=self.base_friction_limit))


class FeatureBuilder:
    """Builds the observation vector and maps policy actions to ``(steer, speed)``."""

    def __init__(self, cfg: FeatureConfig | None = None):
        self.cfg = cfg or FeatureConfig()
        if self.cfg.mode not in ("residual", "e2e"):
            raise ValueError(f"unknown mode {self.cfg.mode}")
        self.track: Track | None = None
        self._hint = None

    # ---------------------------------------------------------------- spaces
    @property
    def frame_dim(self) -> int:
        n = self.cfg.lidar_beams + 4 + 2  # lidar, odometry, previous command
        if self.cfg.mode == "residual":
            n += 2 + 2 * len(self.cfg.preview_s) + 2  # tracking error, preview, base command
        return n

    PRIV_DIM = 4  # len(Conditions.as_vector())

    @property
    def obs_dim(self) -> int:
        return self.frame_dim * self.cfg.history + (self.PRIV_DIM if self.cfg.privileged else 0)

    def reset(self, track: Track) -> None:
        self.track = track
        self._hint = None
        self._frames: list[np.ndarray] = []

    # ----------------------------------------------------------- observation
    def lidar(self, scan: np.ndarray) -> np.ndarray:
        n = self.cfg.lidar_beams
        scan = np.asarray(scan, dtype=np.float32)
        usable = (len(scan) // n) * n
        pooled = scan[:usable].reshape(n, -1).min(axis=1)
        return np.clip(pooled, 0.0, self.cfg.lidar_range) / self.cfg.lidar_range

    def observe(self, state: VehicleState, base_cmd: tuple[float, float] | None,
                prev_cmd: tuple[float, float], conditions=None) -> np.ndarray:
        frame = self.frame(state, base_cmd, prev_cmd)
        if self.cfg.history > 1:
            if not self._frames:
                self._frames = [frame] * self.cfg.history
            self._frames = [frame, *self._frames[:-1]]
            obs = np.concatenate(self._frames)
        else:
            obs = frame
        if self.cfg.privileged:
            obs = np.concatenate([obs, conditions.as_vector()])
        return obs

    def frame(self, state: VehicleState, base_cmd: tuple[float, float] | None,
              prev_cmd: tuple[float, float]) -> np.ndarray:
        parts = [
            self.lidar(state.scan),
            [state.v / V_NORM, state.yaw_rate / 5.0, state.beta, state.steer / MAX_STEER],
            [prev_cmd[0] / MAX_STEER, prev_cmd[1] / V_NORM],
        ]
        if self.cfg.mode == "residual":
            rl = self.track.raceline
            s, d, self._hint = rl.project(state.pose, self._hint)
            i = int(np.searchsorted(rl.s, s, side="right") - 1)
            heading_err = float(wrap_angle(state.yaw - rl.psi[i]))
            ss = s + np.asarray(self.cfg.preview_s)
            parts += [
                [np.clip(d, -2.0, 2.0), heading_err],
                np.clip(rl.interp(ss, rl.kappa), -3.0, 3.0),
                rl.interp(ss, rl.vx) / V_NORM,
                [base_cmd[0] / MAX_STEER, base_cmd[1] / V_NORM],
            ]
        return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])

    # ---------------------------------------------------------------- action
    def command(self, action: np.ndarray, base_cmd: tuple[float, float] | None) -> tuple[float, float]:
        """Map a policy action in [-1, 1]^2 to a ``(steer, speed)`` command."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        c = self.cfg
        if c.mode == "residual":
            steer = base_cmd[0] + c.d_steer_max * a[0]
            if c.speed_residual == "scale":
                speed = base_cmd[1] * float(np.exp(c.speed_log_range * a[1]))
            else:
                speed = base_cmd[1] + c.d_speed_max * a[1]
        else:
            steer = MAX_STEER * a[0]
            speed = c.e2e_speed_min + 0.5 * (a[1] + 1.0) * (c.e2e_speed_max - c.e2e_speed_min)
        return float(np.clip(steer, -MAX_STEER, MAX_STEER)), float(np.clip(speed, 0.0, c.speed_cap))
