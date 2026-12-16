"""Thin, single-agent wrapper around ``f1tenth_gym`` (v1.0) used by every stage.

The wrapper adds what the raw gym lacks for benchmarking:

* a fixed control rate (default 25 Hz on a 100 Hz physics step, as in the benchmark),
* random starts on the centerline,
* progress / lap timing from the centerline projection,
* a footprint-vs-map collision check (in addition to the gym's iTTC check),
* a flat ``VehicleState`` the controllers consume.

Later stages (residual RL, safety filter, domain randomisation) build on
``RaceSim`` rather than on the gym directly, so their numbers stay comparable
with the classical baselines.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from scipy import ndimage

from .track import Track

# Single-track model parameters of the F1TENTH car (f1tenth_gym defaults; identical
# to the Unifying F1TENTH benchmark's vehicle_params).
VEHICLE_PARAMS: dict = {
    "mu": 1.0489,
    "C_Sf": 4.718,
    "C_Sr": 5.4562,
    "lf": 0.15875,
    "lr": 0.17145,
    "h": 0.074,
    "m": 3.74,
    "I": 0.04712,
    "s_min": -0.4189,
    "s_max": 0.4189,
    "sv_min": -3.2,
    "sv_max": 3.2,
    "v_switch": 7.319,
    "a_max": 9.51,
    "v_min": -5.0,
    "v_max": 20.0,
    "width": 0.31,
    "length": 0.58,
}
WHEELBASE = VEHICLE_PARAMS["lf"] + VEHICLE_PARAMS["lr"]
MAX_RANGE = 30.0  # gym LiDAR max range [m]


@dataclass
class SimConfig:
    timestep: float = 0.01  # physics step [s]
    control_steps: int = 4  # physics steps per control step -> 25 Hz
    model: str = "st"  # single-track dynamic model
    integrator: str = "rk4"
    num_beams: int = 1080
    lap_fraction: float = 0.995  # progress that counts as a completed lap
    min_lap_time: float = 5.0  # s, guards against counting a lap at the start line
    max_time: float = 250.0  # s, episode time-out
    params: dict = field(default_factory=lambda: copy.deepcopy(VEHICLE_PARAMS))

    @property
    def control_dt(self) -> float:
        return self.timestep * self.control_steps


@dataclass
class Conditions:
    """Perturbations of the nominal simulator, for domain randomisation and stress tests (Stage 4)."""

    mu_scale: float = 1.0  # tyre friction multiplier
    delay_steps: int = 0  # extra actuation delay, in control steps (40 ms each at 25 Hz)
    scan_noise: float = 0.0  # LiDAR range noise std [m]
    odom_noise: float = 0.0  # speed / yaw-rate noise std [m/s, rad/s]
    # Stage 5 stress tests only (not randomised in training, not seen by privileged teachers)
    steer_bias: float = 0.0  # constant steering offset added to every command [rad]
    speed_gain: float = 1.0  # actual / commanded speed set-point (weak motor < 1)
    mass_scale: float = 1.0  # payload: mass and yaw inertia multiplier
    scan_dropout: float = 0.0  # fraction of LiDAR beams that return max range each scan

    def as_vector(self) -> np.ndarray:
        """Normalised vector for privileged (teacher) observations."""
        return np.array([self.mu_scale - 1.0, self.delay_steps / 3.0, self.scan_noise / 0.05,
                         self.odom_noise / 0.2], dtype=np.float32)


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    v: float  # longitudinal speed [m/s]
    yaw_rate: float
    beta: float  # slip angle at the centre of mass
    steer: float  # current front-wheel angle
    scan: np.ndarray | None = None

    @property
    def pose(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw])


@dataclass
class StepInfo:
    t: float
    s: float  # arclength along the centerline
    d: float  # lateral offset from the centerline (left positive)
    progress: float  # fraction of a lap since the start
    collision: bool
    lap_complete: bool
    timeout: bool

    @property
    def done(self) -> bool:
        return self.collision or self.lap_complete or self.timeout


class RaceSim:
    """One car on one track."""

    def __init__(self, track: Track, cfg: SimConfig | None = None, seed: int = 0):
        self.track = track
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(seed)
        self.env = gym.make(
            "f1tenth_gym:f1tenth-v0",
            config={
                "map": track.to_gym_track(),
                "num_agents": 1,
                "timestep": self.cfg.timestep,
                "integrator": self.cfg.integrator,
                "model": self.cfg.model,
                "control_input": ["speed", "steering_angle"],
                "observation_config": {
                    "type": "features",
                    "features": ["scan", "pose_x", "pose_y", "pose_theta", "linear_vel_x",
                                 "ang_vel_z", "beta", "delta", "collision"],
                },
                "params": self.cfg.params,
                "reset_config": {"type": None},
            },
        ).unwrapped

        # distance transform of free space, for the footprint collision check
        occ = track.occupancy_grid()
        self._dt = ndimage.distance_transform_edt(occ > 0) * track.spec.resolution
        L, W = self.cfg.params["length"], self.cfg.params["width"]
        self._corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, W / 2], [-L / 2, -W / 2]])

        self.t = 0.0
        self._s_prev = 0.0
        self._dist = 0.0
        self._hint = None
        self._progress = 0.0
        self.conditions = Conditions()
        self._cmd_queue: list[np.ndarray] = []

    def set_conditions(self, cond: Conditions) -> None:
        """Apply perturbations; they persist across resets until changed."""
        if (cond.mu_scale, cond.mass_scale) != (self.conditions.mu_scale, self.conditions.mass_scale):
            params = copy.deepcopy(self.cfg.params)
            params["mu"] = self.cfg.params["mu"] * cond.mu_scale
            params["m"] = self.cfg.params["m"] * cond.mass_scale
            params["I"] = self.cfg.params["I"] * cond.mass_scale
            self.env.update_params(params)
        self.conditions = cond

    # ------------------------------------------------------------------ helpers
    def _in_wall(self, pose: np.ndarray) -> bool:
        c, s = np.cos(pose[2]), np.sin(pose[2])
        pts = self._corners @ np.array([[c, s], [-s, c]]) + pose[:2]
        ox, oy = self.track.spec.origin[:2]
        cols = ((pts[:, 0] - ox) / self.track.spec.resolution).astype(int)
        rows = ((pts[:, 1] - oy) / self.track.spec.resolution).astype(int)
        h, w = self._dt.shape
        if np.any((cols < 0) | (cols >= w) | (rows < 0) | (rows >= h)):
            return True
        return bool(np.any(self._dt[rows, cols] <= 0.0))

    def _state(self, obs) -> VehicleState:
        o = obs["agent_0"]
        c = self.conditions
        scan, v, yaw_rate = o["scan"], float(o["linear_vel_x"]), float(o["ang_vel_z"])
        if c.scan_noise > 0:
            scan = np.maximum(scan + self.rng.normal(0.0, c.scan_noise, scan.shape), 0.0)
        if c.scan_dropout > 0:
            scan = np.where(self.rng.random(scan.shape) < c.scan_dropout, MAX_RANGE, scan)
        if c.odom_noise > 0:
            v += float(self.rng.normal(0.0, c.odom_noise))
            yaw_rate += float(self.rng.normal(0.0, c.odom_noise))
        return VehicleState(
            x=float(o["pose_x"]), y=float(o["pose_y"]), yaw=float(o["pose_theta"]),
            v=v, yaw_rate=yaw_rate, beta=float(o["beta"]), steer=float(o["delta"]), scan=scan,
        )

    def _info(self, state: VehicleState, gym_collision: bool) -> StepInfo:
        s, d, self._hint = self.track.centerline.project(state.pose, self._hint)
        L = self.track.length
        ds = (s - self._s_prev + L / 2) % L - L / 2  # signed arclength step, wrap-safe
        self._s_prev = s
        self._dist += ds
        self._progress = max(self._dist, 0.0) / L
        collision = bool(gym_collision) or self._in_wall(state.pose)
        lap = self._progress >= self.cfg.lap_fraction and self.t > self.cfg.min_lap_time
        return StepInfo(
            t=self.t, s=s, d=d, progress=self._progress, collision=collision,
            lap_complete=lap, timeout=self.t >= self.cfg.max_time,
        )

    # --------------------------------------------------------------------- API
    @property
    def distance(self) -> float:
        """Signed arclength driven along the centerline since the last reset [m]."""
        return self._dist

    def reset(self, s0: float | None = None, pose: np.ndarray | None = None) -> tuple[VehicleState, StepInfo]:
        """Reset at standstill. ``s0`` = start arclength on the centerline (random if None)."""
        if pose is None:
            if s0 is None:
                s0 = float(self.rng.uniform(0.0, self.track.length))
            pose = self.track.start_pose(s0)
        obs, _ = self.env.reset(options={"poses": np.asarray(pose, dtype=np.float64)[None, :]})
        self.t = 0.0
        self._dist = 0.0
        self._progress = 0.0
        self._s_prev, _, self._hint = self.track.centerline.project(pose)
        self._cmd_queue = [np.zeros((1, 2))] * self.conditions.delay_steps
        state = self._state(obs)
        return state, self._info(state, False)

    def step(self, steer: float, speed: float) -> tuple[VehicleState, StepInfo]:
        c = self.conditions
        action = np.array([[steer + c.steer_bias, speed * c.speed_gain]], dtype=np.float64)
        if self.conditions.delay_steps > 0:
            self._cmd_queue.append(action)
            action = self._cmd_queue.pop(0)
        collided = False
        for _ in range(self.cfg.control_steps):
            obs, _, _, _, _ = self.env.step(action)
            self.t += self.cfg.timestep
            collided |= bool(obs["agent_0"]["collision"])
            if collided:
                break
        state = self._state(obs)
        return state, self._info(state, collided)

    def close(self):
        self.env.close()
