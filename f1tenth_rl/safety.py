"""Predictive safety filter with a backup controller (Stage 3).

At every control step the filter asks: if I apply the proposed command now and then
hand over to a known-safe backup controller, does the car stay clear of the walls
for the next ``horizon`` seconds? It answers by rolling out the same single-track
dynamic model the simulator uses (CommonRoad ST model, RK4, the gym's speed and
steering loops) and checking the car's footprint against the map's distance field.

* Safe: the proposed command passes through unchanged.
* Unsafe: the filter applies the backup command instead (an intervention).

This is the backup-policy form of a predictive safety filter (Wabersich & Zeilinger,
2018; Bastani et al., 2021): the learned policy is free to race, and the filter only
steps in when the policy's command would leave no safe way out. The backup is the
Stage 1 Pure Pursuit, slowed down, which finished every benchmark lap without a crash.

The filter is model-based, so its guarantee is only as good as the model. Stage 4
randomises friction and delay to measure what happens when the model is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from f1tenth_gym.envs.dynamic_models import pid_accl, pid_steer, vehicle_dynamics_st
from numba import njit
from scipy import ndimage

from .controllers.pure_pursuit import PurePursuit, PurePursuitConfig
from .sim import VEHICLE_PARAMS, VehicleState
from .track import Track
from .tyre_models import TyreModel, make_dynamics


@dataclass
class SafetyFilterConfig:
    horizon: float = 1.5  # s of look-ahead
    control_dt: float = 0.04  # s, matches the 25 Hz control rate
    physics_dt: float = 0.01  # s, rollout integration step (RK4), same as the simulator
    margin: float = 0.08  # m of extra clearance required around the footprint
    commit_steps: int = 1  # control steps the proposed command is held before the backup takes over
    backup_speed_scale: float = 0.85  # backup = Stage 1 Pure Pursuit at 85% of raceline speed
    tyre: TyreModel | None = None  # tyres the prediction assumes; None = the gym's linear tyres (Stage 7)


P = VEHICLE_PARAMS
_PARAMS = np.array([P["mu"], P["C_Sf"], P["C_Sr"], P["lf"], P["lr"], P["h"], P["m"], P["I"], P["s_min"],
                    P["s_max"], P["sv_min"], P["sv_max"], P["v_switch"], P["a_max"], P["v_min"], P["v_max"]])


@njit(cache=True)
def _dyn(x, u, p):
    return vehicle_dynamics_st(x, u, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
                               p[12], p[13], p[14], p[15])


@njit(cache=True)
def _rk4(x, steer_cmd, speed_cmd, dt, n, p):
    for _ in range(n):
        # like the gym: the speed / steering loops run once per physics step, and their
        # output is held across the RK4 stages
        u = np.array([pid_steer(steer_cmd, x[2], p[11]), pid_accl(speed_cmd, x[3], p[13], p[15], p[14])])
        k1 = _dyn(x, u, p)
        k2 = _dyn(x + 0.5 * dt * k1, u, p)
        k3 = _dyn(x + 0.5 * dt * k2, u, p)
        k4 = _dyn(x + dt * k3, u, p)
        x = x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def make_rk4(dynamics):
    """``_rk4`` for another njit-compiled dynamics function, e.g. ``tyre_models.make_dynamics(...)``."""

    @njit(cache=False)
    def dyn(x, u, p):
        return dynamics(x, u, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11],
                        p[12], p[13], p[14], p[15])

    @njit(cache=False)
    def rk4(x, steer_cmd, speed_cmd, dt, n, p):
        for _ in range(n):
            u = np.array([pid_steer(steer_cmd, x[2], p[11]), pid_accl(speed_cmd, x[3], p[13], p[15], p[14])])
            k1 = dyn(x, u, p)
            k2 = dyn(x + 0.5 * dt * k1, u, p)
            k3 = dyn(x + 0.5 * dt * k2, u, p)
            k4 = dyn(x + dt * k3, u, p)
            x = x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x

    return rk4


@njit(cache=True)
def _clearance(x, y, yaw, corners, dist, ox, oy, res):
    """Smallest wall distance over the footprint's sample points (<= 0 means inside a wall)."""
    c, s = np.cos(yaw), np.sin(yaw)
    h, w = dist.shape
    best = 1e9
    for k in range(corners.shape[0]):
        px = x + c * corners[k, 0] - s * corners[k, 1]
        py = y + s * corners[k, 0] + c * corners[k, 1]
        col = int((px - ox) / res)
        row = int((py - oy) / res)
        if col < 0 or col >= w or row < 0 or row >= h:
            return -1.0
        d = dist[row, col]
        best = min(best, d)
    return best


@lru_cache(maxsize=8)
def _tyre_rk4(tyre: TyreModel):
    return make_rk4(make_dynamics(tyre))


class SafetyFilter:
    def __init__(self, track: Track, cfg: SafetyFilterConfig | None = None, params: dict | None = None):
        self.cfg = cfg or SafetyFilterConfig()
        self.track = track
        self.params = _PARAMS.copy() if params is None else np.array([params[k] for k in (
            "mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I", "s_min", "s_max", "sv_min", "sv_max", "v_switch",
            "a_max", "v_min", "v_max")])
        self._rk4 = _rk4 if self.cfg.tyre is None else _tyre_rk4(self.cfg.tyre)
        occ = track.occupancy_grid()
        self._dist = (ndimage.distance_transform_edt(occ > 0) * track.spec.resolution).astype(np.float64)
        self._origin = track.spec.origin[:2]
        self._res = track.spec.resolution
        L, W = P["length"], P["width"]
        # corners plus edge midpoints, so a thin wall corner cannot slip between two samples
        xs, ys = np.meshgrid([-L / 2, 0.0, L / 2], [-W / 2, 0.0, W / 2])
        self._pts = np.column_stack([xs.ravel(), ys.ravel()])
        self._pts = self._pts[~((self._pts[:, 0] == 0) & (self._pts[:, 1] == 0))]
        self.backup = PurePursuit(PurePursuitConfig(speed_scale=self.cfg.backup_speed_scale))
        self.backup.reset(track)
        self._rollout_pp = PurePursuit(PurePursuitConfig(speed_scale=self.cfg.backup_speed_scale))
        self._rollout_pp.reset(track)
        self.n_checks = 0
        self.n_interventions = 0
        self._prev_steer = 0.0
        self.last_rollout: np.ndarray | None = None

    def reset(self) -> None:
        self.backup.reset(self.track)
        self._rollout_pp.reset(self.track)
        self.n_checks = 0
        self.n_interventions = 0
        self._prev_steer = 0.0

    @property
    def intervention_rate(self) -> float:
        return self.n_interventions / max(self.n_checks, 1)

    def min_clearance(self, state: VehicleState, cmd: tuple[float, float], record: bool = False) -> float:
        """Minimum footprint clearance over the rollout: ``cmd`` first, then the backup."""
        c = self.cfg
        # the gym reports v_x = v cos(beta); the model state holds the speed along the velocity vector
        v = state.v / max(np.cos(state.beta), 0.2)
        x = np.array([state.x, state.y, state.steer, v, state.yaw, state.yaw_rate, state.beta])
        n_sub = max(1, round(c.control_dt / c.physics_dt))
        n_steps = max(1, round(c.horizon / c.control_dt))
        ox, oy = self._origin
        worst = 1e9
        traj = [] if record else None
        self._rollout_pp._hint = self.backup._hint  # warm start: a global search can snap to a nearby straight
        prev_steer = self._prev_steer
        for k in range(n_steps):
            if k < c.commit_steps:
                steer, speed = cmd
            else:
                vs = VehicleState(x=x[0], y=x[1], yaw=x[4], v=x[3] * np.cos(x[6]), yaw_rate=x[5], beta=x[6],
                                  steer=x[2])
                steer, speed = self._rollout_pp.act(vs)
            for j in range(n_sub):
                # the gym delays every steering command by two physics steps
                s_eff = prev_steer if j < 2 else steer
                x = self._rk4(x, float(s_eff), float(speed), c.physics_dt, 1, self.params)
                worst = min(worst, _clearance(x[0], x[1], x[4], self._pts, self._dist, ox, oy, self._res))
            prev_steer = steer
            if traj is not None:
                traj.append(x[[0, 1, 4]].copy())
            if worst < c.margin and not record:
                break
        if record:
            self.last_rollout = np.asarray(traj)
        return worst

    def filter(self, state: VehicleState, cmd: tuple[float, float]) -> tuple[tuple[float, float], bool]:
        """Return ``(command to apply, intervened)``."""
        self.n_checks += 1
        backup_cmd = self.backup.act(state)  # keep the backup's projection hint warm every step
        if self.min_clearance(state, cmd) >= self.cfg.margin:
            out, intervened = cmd, False
        else:
            self.n_interventions += 1
            out, intervened = backup_cmd, True
        self._prev_steer = float(out[0])
        return out, intervened


class FilteredController:
    """Wrap any ``Controller`` with a ``SafetyFilter``; logs interventions per lap."""

    def __init__(self, inner, cfg: SafetyFilterConfig | None = None, params: dict | None = None):
        self.inner = inner
        self.cfg = cfg or SafetyFilterConfig()
        self.params = params
        self.name = f"{inner.name}+filter"
        self._filters: dict[str, SafetyFilter] = {}
        self.filter: SafetyFilter | None = None
        self.interventions: list[bool] = []

    def reset(self, track: Track) -> None:
        self.inner.reset(track)
        if track.name not in self._filters:
            self._filters[track.name] = SafetyFilter(track, self.cfg, self.params)
        self.filter = self._filters[track.name]
        self.filter.reset()
        self.interventions = []

    def act(self, state: VehicleState) -> tuple[float, float]:
        cmd, intervened = self.filter.filter(state, self.inner.act(state))
        self.interventions.append(intervened)
        return cmd
