"""Lap-time evaluation protocol shared by every controller in the project.

Protocol (mirrors the Unifying F1TENTH benchmark, arXiv:2402.18558):
each trial starts at standstill from a uniformly random point on the centerline
and runs until one full lap is completed, the car hits a wall, or 250 s pass.
The reported lap time therefore includes the standing start.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .controllers.base import Controller
from .sim import Conditions, RaceSim, SimConfig
from .track import Track


@dataclass
class LapResult:
    track: str
    controller: str
    trial: int
    start_s: float
    lap_time: float  # s; NaN if the lap was not completed
    completed: bool
    collision: bool
    progress: float
    mean_speed: float
    max_speed: float
    mean_abs_lat_error: float  # m, distance to the raceline
    max_abs_lat_error: float
    compute_ms: float  # mean controller time per step
    trajectory: np.ndarray | None = field(default=None, repr=False)  # (T, 6): t, x, y, yaw, v, steer

    def row(self) -> dict:
        d = asdict(self)
        d.pop("trajectory")
        return d


def run_lap(
    sim: RaceSim,
    controller: Controller,
    start_s: float | None = None,
    trial: int = 0,
    record: bool = False,
) -> LapResult:
    state, info = sim.reset(s0=start_s)
    controller.reset(sim.track)
    rl = sim.track.raceline
    hint = None
    traj, lat, speeds, compute = [], [], [], []
    start_s_used = info.s

    while not info.done:
        t0 = time.perf_counter()
        steer, speed = controller.act(state)
        compute.append(time.perf_counter() - t0)
        state, info = sim.step(steer, speed)
        speeds.append(state.v)
        if rl is not None:
            _, d, hint = rl.project(state.pose, hint)
            lat.append(abs(d))
        if record:
            traj.append([info.t, state.x, state.y, state.yaw, state.v, state.steer])

    lat = np.asarray(lat) if lat else np.array([np.nan])
    return LapResult(
        track=sim.track.name,
        controller=controller.name,
        trial=trial,
        start_s=float(start_s_used),
        lap_time=float(info.t) if info.lap_complete else float("nan"),
        completed=bool(info.lap_complete),
        collision=bool(info.collision),
        progress=float(info.progress),
        mean_speed=float(np.mean(speeds)),
        max_speed=float(np.max(speeds)),
        mean_abs_lat_error=float(np.mean(lat)),
        max_abs_lat_error=float(np.max(lat)),
        compute_ms=1e3 * float(np.mean(compute)),
        trajectory=np.asarray(traj) if record else None,
    )


def evaluate(
    controller: Controller,
    track: Track,
    n_trials: int = 10,
    seed: int = 12345,
    sim_cfg: SimConfig | None = None,
    record: bool = False,
    conditions: Conditions | None = None,
) -> list[LapResult]:
    """Run ``n_trials`` random-start laps of ``controller`` on ``track`` (optionally perturbed)."""
    sim = RaceSim(track, sim_cfg, seed=seed)
    if conditions is not None:
        sim.set_conditions(conditions)
    rng = np.random.default_rng(seed)
    starts = rng.uniform(0.0, track.length, size=n_trials)
    results = [run_lap(sim, controller, float(s0), trial=i, record=record) for i, s0 in enumerate(starts)]
    sim.close()
    return results


def summarise(results: list[LapResult]) -> dict:
    times = np.array([r.lap_time for r in results if r.completed])
    return {
        "track": results[0].track,
        "controller": results[0].controller,
        "trials": len(results),
        "completion_rate": float(np.mean([r.completed for r in results])),
        "collision_rate": float(np.mean([r.collision for r in results])),
        "lap_time_mean": float(times.mean()) if len(times) else float("nan"),
        "lap_time_std": float(times.std()) if len(times) else float("nan"),
        "lap_time_best": float(times.min()) if len(times) else float("nan"),
        "mean_abs_lat_error": float(np.nanmean([r.mean_abs_lat_error for r in results])),
        "max_speed": float(np.max([r.max_speed for r in results])),
        "compute_ms": float(np.mean([r.compute_ms for r in results])),
    }
