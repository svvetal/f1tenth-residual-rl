"""Higher-fidelity tyre model for model-mismatch stress tests (Stage 5).

f1tenth_gym's single-track model ("st") uses *linear* tyres: lateral force grows without
bound with slip angle (``F_y = mu * C_S * F_z * alpha``), so the car never really runs out
of grip. Every policy and the safety filter in this repo were built on that model.

Here the same 7-state single-track model gets saturating tyres:

* Fiala brush-model lateral force per axle (the standard model in vehicle-dynamics work such
  as drifting control). It has exactly the gym's cornering stiffness at small slip, so the
  policies feel the same car in normal driving, but the force levels off smoothly and is capped
  at ``D * mu * F_z`` (``D`` = grip ceiling in units of the gym's ``mu``). Beyond the peak the
  tyre slides at ``slide * D * mu * F_z`` (``slide < 1`` gives the snap of a real tyre);
* exact (not small-angle) axle slip angles;
* longitudinal load transfer as in the gym, plus an optional friction circle: longitudinal
  acceleration uses up grip that is then not available laterally.

The F1TENTH racelines here peak at about 1.3 g of lateral acceleration, which the gym's linear
tyres deliver with ``mu = 1.05``. A ceiling of ``D = 1.5`` leaves headroom; ``D = 1.0`` makes the
nominal raceline physically impossible, so a controller must slow down to survive.

``use_tyre_model(TyreModel(...))`` swaps the gym's "st" dynamics for this one in the current
process, so it must be called before ``RaceSim`` steps (in every worker process).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit


@dataclass(frozen=True)
class TyreModel:
    D: float = 1.5  # grip ceiling: peak lateral force / (mu * F_z)
    slide: float = 1.0  # force beyond the peak, as a fraction of the peak
    friction_circle: bool = False


# Stage 7: one saturating tyre per env worker, so every batch mixes grip levels. The ceilings (units of
# mu * F_z) deliberately sit between the ones in the test grid (scripts/evaluate_model_mismatch.py:
# 1.25, 1.5, 2.0), and the last one slides at 80% of peak force and shares grip with braking.
GRIP_TRAIN = [TyreModel(D=1.1), TyreModel(D=1.4), TyreModel(D=1.7),
              TyreModel(D=1.4, slide=0.8, friction_circle=True)]
GRIP_EVAL = TyreModel(D=1.4, slide=0.8, friction_circle=True)  # checkpoint selection

_ORIGINAL_ST = None


@lru_cache(maxsize=16)
def make_dynamics(tm: TyreModel):
    """njit-compiled drop-in replacement for f1tenth_gym's ``vehicle_dynamics_st``."""
    from f1tenth_gym.envs import dynamic_models as dm

    st = _ORIGINAL_ST or dm.vehicle_dynamics_st
    steering_constraint, accl_constraints = dm.steering_constraint, dm.accl_constraints
    Dm, slide, circle = float(tm.D), float(tm.slide), bool(tm.friction_circle)

    @njit(cache=False)
    def fiala(alpha, C):
        """Lateral force / (mu * F_z) for normalised cornering stiffness C (the gym's C_S)."""
        t = np.tan(alpha)
        if abs(t) >= 3.0 * Dm / C:  # whole contact patch sliding
            return slide * Dm * np.sign(t)
        return C * t - C * C * abs(t) * t / (3.0 * Dm) + C ** 3 * t ** 3 / (27.0 * Dm * Dm)

    @njit(cache=False)
    def dynamics(x, u_init, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max,
                 v_switch, a_max, v_min, v_max):
        V = x[3]
        if V < 0.5:  # same kinematic blend as the gym at walking speed
            return st(x, u_init, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max,
                      v_switch, a_max, v_min, v_max)
        g = 9.81
        DELTA, PSI, PSI_DOT, BETA = x[2], x[4], x[5], x[6]
        steer_vel = steering_constraint(DELTA, u_init[0], s_min, s_max, sv_min, sv_max)
        accl = accl_constraints(V, u_init[1], v_switch, a_max, v_min, v_max)
        a_lim = mu * Dm * g
        if circle and abs(accl) > a_lim:  # tyres cannot transmit more than the grip
            accl = a_lim * np.sign(accl)
        L = lf + lr
        Fzf = m * (g * lr - accl * h) / L
        Fzr = m * (g * lf + accl * h) / L
        vx = V * np.cos(BETA)
        vy = V * np.sin(BETA)
        alpha_f = DELTA - np.arctan2(vy + lf * PSI_DOT, vx)
        alpha_r = -np.arctan2(vy - lr * PSI_DOT, vx)
        scale = 1.0
        if circle:
            r = accl / a_lim
            scale = np.sqrt(max(0.0, 1.0 - r * r))
        Fyf = mu * Fzf * fiala(alpha_f, C_Sf) * scale
        Fyr = mu * Fzr * fiala(alpha_r, C_Sr) * scale
        f = np.empty(7)
        f[0] = V * np.cos(PSI + BETA)
        f[1] = V * np.sin(PSI + BETA)
        f[2] = steer_vel
        f[3] = accl
        f[4] = PSI_DOT
        f[5] = (lf * Fyf * np.cos(DELTA) - lr * Fyr) / I
        f[6] = (Fyf * np.cos(DELTA) + Fyr) / (m * V) - PSI_DOT
        return f

    return dynamics


def use_tyre_model(tm: TyreModel | None) -> None:
    """Make f1tenth_gym's "st" model use ``tm`` (or restore the linear tyres with ``None``)."""
    global _ORIGINAL_ST
    from f1tenth_gym.envs import dynamic_models as dm

    if _ORIGINAL_ST is None:
        _ORIGINAL_ST = dm.vehicle_dynamics_st
    dm.vehicle_dynamics_st = _ORIGINAL_ST if tm is None else make_dynamics(tm)
