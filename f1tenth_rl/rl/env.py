"""Gymnasium environment for residual and end-to-end racing policies.

One episode = a standing start from a random point on a randomly chosen track,
then up to ``max_steps`` control steps (default 1000 = 40 s at 25 Hz, more than
one lap on every benchmark map). Completing a lap does not end the episode, so
the policy keeps learning flying-lap behaviour too. A wall hit ends it.

Reward per control step (all terms dimensionless):

    r = progress / (V_NORM * dt)                 centerline metres gained, ~1 at 8 m/s
        - w_res * ||a||^2                        residual mode only: stay near the base
        - w_smooth * ||a - a_prev||^2            no chattering
        - crash_penalty * [collision]

Progress along the centerline is the same quantity the lap timer uses, so
maximising it is minimising lap time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from ..sim import Conditions, RaceSim, SimConfig
from ..track import Track
from .features import V_NORM, FeatureBuilder, FeatureConfig


@dataclass
class RewardConfig:
    w_residual: float = 0.05
    w_smooth: float = 0.05
    crash_penalty: float = 10.0
    w_intervene: float = 0.3  # per step the safety filter overrides the policy (Stage 3)
    stall_window: int = 75  # steps (3 s)
    stall_progress: float = 0.5  # m that must be gained over the window after the first 2 s


@dataclass
class EnvConfig:
    tracks: tuple = ("aut", "esp", "gbr", "mco")
    max_steps: int = 1000
    features: FeatureConfig = field(default_factory=FeatureConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    safety_filter: bool = False  # Stage 3: run the predictive safety filter inside the env
    # Stage 4 domain randomisation: (low, high) ranges sampled uniformly at every reset; None = nominal
    randomize: dict | None = None


DR_RANGES = {"mu_scale": (0.6, 1.1), "delay_steps": (0, 2), "scan_noise": (0.0, 0.05), "odom_noise": (0.0, 0.2)}


class RacingEnv(gym.Env):
    metadata = {"render_modes": []}  # noqa: RUF012 (gymnasium convention)

    def __init__(self, cfg: EnvConfig | None = None, seed: int | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.features = FeatureBuilder(self.cfg.features)
        self.residual = self.cfg.features.mode == "residual"
        self._rng = np.random.default_rng(seed)
        self.tracks = {name: Track(name) for name in self.cfg.tracks}
        self.sims = {name: RaceSim(t, self.cfg.sim, seed=int(self._rng.integers(1 << 31)))
                     for name, t in self.tracks.items()}
        self.base = self.cfg.features.make_base()
        self.filters = {}
        if self.cfg.safety_filter:
            from ..safety import SafetyFilter

            self.filters = {name: SafetyFilter(t) for name, t in self.tracks.items()}

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.features.obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.sim: RaceSim | None = None
        self.track: Track | None = None

    # ------------------------------------------------------------------ helpers
    def _base_cmd(self):
        return self.base.act(self.state) if self.residual else None

    def _sample_conditions(self) -> Conditions:
        r = self.cfg.randomize
        if not r:
            return Conditions()
        kw = {}
        for k, (lo, hi) in r.items():
            kw[k] = int(self._rng.integers(lo, hi + 1)) if k == "delay_steps" else float(self._rng.uniform(lo, hi))
        return Conditions(**kw)

    def _obs(self):
        self._base = self._base_cmd()
        return self.features.observe(self.state, self._base, self._prev_cmd, self.conditions)

    # --------------------------------------------------------------------- API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        name = options.get("track") or self.cfg.tracks[int(self._rng.integers(len(self.cfg.tracks)))]
        self.track, self.sim = self.tracks[name], self.sims[name]
        s0 = options.get("s0", float(self._rng.uniform(0.0, self.track.length)))
        self.conditions = options.get("conditions") or self._sample_conditions()
        self.sim.set_conditions(self.conditions)
        self.state, _info = self.sim.reset(s0=s0)
        self.base.reset(self.track)
        self.features.reset(self.track)
        self.filter = self.filters.get(name)
        if self.filter is not None:
            self.filter.reset()
        self._prev_cmd = (0.0, 0.0)
        self._prev_action = np.zeros(2)
        self._steps = 0
        self._dist_hist = [0.0]
        self._laps_done = 0
        self._lap_start_t = 0.0
        return self._obs(), {"track": name}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        cmd = self.features.command(a, self._base)
        intervened = False
        if self.filter is not None:
            cmd, intervened = self.filter.filter(self.state, cmd)
        d0 = self.sim.distance
        self.state, info = self.sim.step(*cmd)
        self._steps += 1
        progress = self.sim.distance - d0

        rc = self.cfg.reward
        r = progress / (V_NORM * self.sim.cfg.control_dt)
        if self.residual:
            r -= rc.w_residual * float(a @ a)
        da = a - self._prev_action
        r -= rc.w_smooth * float(da @ da)

        if intervened:
            r -= rc.w_intervene
        terminated = bool(info.collision)
        if terminated:
            r -= rc.crash_penalty

        # stall check: no meaningful progress over the last window
        self._dist_hist.append(self.sim.distance)
        stalled = False
        if self._steps > 50 and len(self._dist_hist) > rc.stall_window:
            stalled = self._dist_hist[-1] - self._dist_hist[-1 - rc.stall_window] < rc.stall_progress
        truncated = (self._steps >= self.cfg.max_steps or info.timeout or stalled) and not terminated

        extra = {"track": self.track.name, "progress": info.progress, "collision": info.collision,
                 "speed": self.state.v, "cmd": cmd,
                 "intervened": intervened}
        # first-lap time (standing start), the benchmark metric
        if info.progress >= 1.0 * self.sim.cfg.lap_fraction and self._laps_done == 0 and info.t > 5.0:
            self._laps_done = 1
            extra["lap_time"] = info.t

        self._prev_cmd = cmd
        self._prev_action = a
        return self._obs(), float(r), terminated, truncated, extra

    def close(self):
        for sim in self.sims.values():
            sim.close()
