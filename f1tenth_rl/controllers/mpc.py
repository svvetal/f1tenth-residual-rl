"""Linear time-varying MPC on a kinematic bicycle model, tracking the raceline.

State ``z = [x, y, v, yaw]``, input ``u = [a, delta]``. At every control step the
model is linearised around the reference trajectory (raceline points spaced by
the planned speed), and a QP is solved with OSQP through cvxpy:

    min  sum_k ||z_k - z_ref_k||^2_Q + ||u_k||^2_R + ||u_k - u_{k-1}||^2_Rd
    s.t. z_{k+1} = A_k z_k + B_k u_k + c_k
         |delta| <= delta_max, |delta_k - delta_{k-1}| <= ddelta_max * dt
         a_min <= a <= a_max, 0 <= v <= v_max

The problem is built once with cvxpy Parameters (DPP), so each step only
updates numbers and warm-starts the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from ..sim import WHEELBASE, VehicleState
from ..track import Raceline, Track, wrap_angle
from .base import Controller

NX, NU = 4, 2


@dataclass
class MPCConfig:
    horizon: int = 10
    dt: float = 0.1  # s between MPC knots (prediction step, not the control rate)
    q: tuple = (25.0, 25.0, 3.0, 8.0)  # x, y, v, yaw
    q_terminal_scale: float = 2.0
    r: tuple = (0.05, 1.0)  # a, delta
    rd: tuple = (0.05, 10.0)  # change of a, delta
    max_steer: float = 0.4
    max_steer_rate: float = 3.2  # rad/s
    a_max: float = 7.5
    a_min: float = -7.5
    v_max: float = 8.0
    speed_scale: float = 1.0
    # The gym tracks speed commands with a P-loop (time constant ~0.2 s), so we command
    # the speed the plan reaches this many knots ahead to compensate the lag.
    speed_cmd_knot: int = 2
    ref_accel: float = 6.0  # m/s^2, acceleration assumed when spacing reference knots
    solver: str = "OSQP"
    solver_opts: dict = field(default_factory=lambda: {"warm_start": True, "eps_abs": 1e-4, "eps_rel": 1e-4,
                                                        "max_iter": 4000, "polish": False})


_A_NZ = (np.array([0, 0, 1, 1, 3]), np.array([2, 3, 2, 3, 2]))
_B_NZ = (np.array([2, 3]), np.array([0, 1]))
_C_NZ = (np.array([0, 1, 3]),)


def linearise(v: float, yaw: float, delta: float, dt: float):
    """Discrete-time Jacobians of the kinematic bicycle about (v, yaw, delta)."""
    c, s = np.cos(yaw), np.sin(yaw)
    A = np.eye(NX)
    A[0, 2] = dt * c
    A[0, 3] = -dt * v * s
    A[1, 2] = dt * s
    A[1, 3] = dt * v * c
    A[3, 2] = dt * np.tan(delta) / WHEELBASE
    B = np.zeros((NX, NU))
    B[2, 0] = dt
    B[3, 1] = dt * v / (WHEELBASE * np.cos(delta) ** 2)
    C = np.zeros(NX)
    C[0] = dt * v * s * yaw
    C[1] = -dt * v * c * yaw
    C[3] = -dt * v * delta / (WHEELBASE * np.cos(delta) ** 2)
    # keep the sparsity pattern fixed (OSQP warm-start updates cannot add non-zeros)
    for M, idx in ((A, _A_NZ), (B, _B_NZ), (C, _C_NZ)):
        vals = M[idx]
        vals[np.abs(vals) < 1e-9] = 1e-9
        M[idx] = vals
    return A, B, C


class KinematicMPC(Controller):
    name = "mpc"

    def __init__(self, cfg: MPCConfig | None = None, raceline: Raceline | None = None):
        self.cfg = cfg or MPCConfig()
        self._fixed_raceline = raceline
        self.raceline: Raceline | None = raceline
        self._hint = None
        self._build()
        self.prev_u = np.zeros((self.cfg.horizon, NU))
        self.predicted: np.ndarray | None = None
        self.n_fail = 0

    # ------------------------------------------------------------- problem
    def _build(self):
        N, cfg = self.cfg.horizon, self.cfg
        self.z = cp.Variable((NX, N + 1))
        self.u = cp.Variable((NU, N))
        self.z0 = cp.Parameter(NX)
        self.zref = cp.Parameter((NX, N + 1))
        self.u_prev = cp.Parameter(NU)
        self.A = [cp.Parameter((NX, NX)) for _ in range(N)]
        self.B = [cp.Parameter((NX, NU)) for _ in range(N)]
        self.C = [cp.Parameter(NX) for _ in range(N)]

        Q = np.diag(cfg.q)
        R = np.diag(cfg.r)
        Rd = np.diag(cfg.rd)
        cost = 0
        cons = [self.z[:, 0] == self.z0]
        for k in range(N):
            w = cfg.q_terminal_scale if k == N - 1 else 1.0
            cost += w * cp.quad_form(self.z[:, k + 1] - self.zref[:, k + 1], Q)
            cost += cp.quad_form(self.u[:, k], R)
            du = self.u[:, k] - (self.u_prev if k == 0 else self.u[:, k - 1])
            cost += cp.quad_form(du, Rd)
            cons += [self.z[:, k + 1] == self.A[k] @ self.z[:, k] + self.B[k] @ self.u[:, k] + self.C[k]]
            cons += [cp.abs(du[1]) <= cfg.max_steer_rate * cfg.dt]
        cons += [
            cp.abs(self.u[1, :]) <= cfg.max_steer,
            self.u[0, :] <= cfg.a_max,
            self.u[0, :] >= cfg.a_min,
            self.z[2, :] <= cfg.v_max,
            self.z[2, :] >= 0.0,
        ]
        self.problem = cp.Problem(cp.Minimize(cost), cons)
        assert self.problem.is_dpp()

    # ------------------------------------------------------------- reference
    def _reference(self, state: VehicleState) -> np.ndarray:
        rl, N, dt = self.raceline, self.cfg.horizon, self.cfg.dt
        s, _, self._hint = rl.project(state.pose, self._hint)
        ref = np.zeros((NX, N + 1))
        s_k = s
        v_reach = max(state.v, 0.0)
        for k in range(N + 1):
            xy = rl.interp(s_k, rl.xy)
            v = float(rl.interp(s_k, rl.vx)) * self.cfg.speed_scale
            i = int(np.searchsorted(rl.s, np.mod(s_k, rl.length), side="right") - 1)
            ref[:, k] = [xy[0], xy[1], v, rl.psi[i]]
            # space the knots by the speed the car can actually reach, so a slow car
            # (e.g. a standing start) is not asked to teleport to far-away points
            v_reach = min(v, v_reach + self.cfg.ref_accel * dt)
            s_k += max(v_reach, 0.5) * dt
        # unwrap the reference heading around the current heading
        ref[3, :] = np.unwrap(ref[3, :])
        ref[3, :] += state.yaw + wrap_angle(ref[3, 0] - state.yaw) - ref[3, 0]
        return ref

    # ------------------------------------------------------------------ API
    def reset(self, track: Track) -> None:
        self.raceline = self._fixed_raceline or track.raceline
        if self.raceline is None:
            raise ValueError(f"Track {track.name} has no raceline; run scripts/generate_racelines.py")
        self._hint = None
        self.prev_u = np.zeros((self.cfg.horizon, NU))
        self.n_fail = 0

    def act(self, state: VehicleState) -> tuple[float, float]:
        cfg = self.cfg
        ref = self._reference(state)
        z0 = np.array([state.x, state.y, max(state.v, 0.0), state.yaw])

        # linearise around the shifted previous solution (falls back to the reference)
        u_guess = np.vstack([self.prev_u[1:], self.prev_u[-1:]])
        z_lin = ref.copy()
        z_lin[:, 0] = z0
        for k in range(cfg.horizon):
            A, B, C = linearise(max(z_lin[2, k], 0.5), z_lin[3, k], u_guess[k, 1], cfg.dt)
            self.A[k].value, self.B[k].value, self.C[k].value = A, B, C

        self.z0.value = z0
        self.zref.value = ref
        self.u_prev.value = np.array([0.0, state.steer])
        try:
            self.problem.solve(solver=cfg.solver, **cfg.solver_opts)
            ok = self.problem.status in ("optimal", "optimal_inaccurate")
        except cp.SolverError:
            ok = False

        if not ok:
            self.n_fail += 1
            # fall back to the shifted previous plan
            self.prev_u = u_guess
            steer = float(np.clip(u_guess[0, 1], -cfg.max_steer, cfg.max_steer))
            return steer, float(ref[2, 1])

        u = self.u.value.T
        self.prev_u = u
        self.predicted = self.z.value
        steer = float(u[0, 1])
        # speed interface: command the planned speed a little ahead (see speed_cmd_knot)
        v_cmd = float(np.clip(self.z.value[2, cfg.speed_cmd_knot], 0.0, cfg.v_max))
        return steer, v_cmd
