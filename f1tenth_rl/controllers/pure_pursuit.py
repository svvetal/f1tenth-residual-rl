"""Speed-adaptive Pure Pursuit on the optimised raceline.

Steering follows Coulter (1992): aim at the point one lookahead distance ``L_d``
ahead on the raceline and command the curvature of the circle through it,

    delta = atan(2 * L * sin(alpha) / L_d),

where ``alpha`` is the bearing of the lookahead point in the car frame and ``L``
the wheelbase. ``L_d`` grows linearly with speed. The speed command is the
raceline's planned speed, capped by the lateral-friction limit implied by the
current steering angle (as in the benchmark's ``GlobalPurePursuit``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim import WHEELBASE, VehicleState
from ..track import Raceline, Track
from .base import Controller

GRAVITY = 9.81


@dataclass
class PurePursuitConfig:
    lookahead_const: float = 0.8  # m
    lookahead_gain: float = 0.6  # m added at v = v_ref_max
    v_ref_max: float = 8.0  # m/s, normalises the lookahead gain
    max_steer: float = 0.4  # rad
    friction_limit: float = 1.5  # lateral "g" used to cap speed from steering
    speed_scale: float = 1.0  # multiply raceline speeds (for ablations)
    speed_cap: float = 8.0  # m/s, raceline top speed; only binds when speed_scale > 1


class PurePursuit(Controller):
    name = "pure_pursuit"

    def __init__(self, cfg: PurePursuitConfig | None = None, raceline: Raceline | None = None):
        self.cfg = cfg or PurePursuitConfig()
        self._fixed_raceline = raceline
        self.raceline: Raceline | None = raceline
        self._hint = None
        self.last_lookahead: np.ndarray | None = None

    def reset(self, track: Track) -> None:
        self.raceline = self._fixed_raceline or track.raceline
        if self.raceline is None:
            raise ValueError(f"Track {track.name} has no raceline; run scripts/generate_racelines.py")
        self._hint = None

    def lookahead_distance(self, v: float) -> float:
        return self.cfg.lookahead_const + self.cfg.lookahead_gain * max(v, 0.0) / self.cfg.v_ref_max

    def act(self, state: VehicleState) -> tuple[float, float]:
        rl = self.raceline
        s, _, self._hint = rl.project(state.pose, self._hint)
        ld = self.lookahead_distance(state.v)
        target = rl.interp(s + ld, rl.xy)
        self.last_lookahead = target

        dx, dy = target[0] - state.x, target[1] - state.y
        # lateral offset of the target in the car frame
        y_car = -np.sin(state.yaw) * dx + np.cos(state.yaw) * dy
        dist2 = dx * dx + dy * dy
        curvature = 2.0 * y_car / max(dist2, 1e-6)
        steer = float(np.clip(np.arctan(WHEELBASE * curvature), -self.cfg.max_steer, self.cfg.max_steer))

        v_ref = float(rl.interp(s, rl.vx)) * self.cfg.speed_scale
        if abs(steer) > 0.03:
            v_ref = min(v_ref, np.sqrt(self.cfg.friction_limit * GRAVITY * WHEELBASE / np.tan(abs(steer))))
        return steer, float(min(v_ref, self.cfg.speed_cap))
