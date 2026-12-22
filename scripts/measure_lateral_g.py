"""How hard does each controller corner? One lap per track, lateral acceleration at every control step.

    python scripts/measure_lateral_g.py        # writes results/lateral_accel.csv (about a minute)

Lateral acceleration is v * (yaw_rate + d(beta)/dt), taken from the same tyre equations the
simulator integrates, so it is exact rather than a finite difference. This is the check that
exposed the unlimited-grip exploit: a real tyre with mu = 1.05 holds about 1 g. (v * yaw_rate alone,
used in an earlier version of this check, overstates it whenever the car is sliding.)
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from f1tenth_gym.envs.dynamic_models import pid_accl, pid_steer, vehicle_dynamics_st

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.safety import FilteredController
from f1tenth_rl.sim import VEHICLE_PARAMS, RaceSim
from f1tenth_rl.track import REPO_ROOT, Track
from f1tenth_rl.tyre_models import TyreModel, make_dynamics, use_tyre_model

REAL = TyreModel(D=1.5, slide=0.8, friction_circle=True)
P = VEHICLE_PARAMS
KEYS = ("mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I", "s_min", "s_max", "sv_min", "sv_max", "v_switch", "a_max",
        "v_min", "v_max")
JOBS = [("Pure Pursuit", {}, None), ("Tuned Pure Pursuit", {"speed_scale": 2.0, "friction_limit": 1.5}, None),
        ("Residual SAC", "sac_residual_s1", None),
        ("Residual SAC, tuned base + filter", "sac_residual_tunedbase_s1", None), ("SAC, grip-limited", "sac_residual_scale_grip_s1", None),
        ("Pure Pursuit, retuned", {"speed_scale": 0.9, "friction_limit": 1.1}, REAL),
        ("SAC, grip-limited", "sac_residual_scale_grip_s1", REAL)]
EDGES = np.arange(0, 7.01, 0.1)


def lap(job):
    warnings.filterwarnings("ignore")
    (name, spec, tyre), track_name = job
    use_tyre_model(tyre)
    dyn = vehicle_dynamics_st if tyre is None else make_dynamics(tyre)
    track = Track(track_name)
    if isinstance(spec, dict):
        ctrl = PurePursuit(PurePursuitConfig(**spec))
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(REPO_ROOT / "results" / "models" / spec)
    if name.endswith("filter"):
        ctrl = FilteredController(ctrl)
    sim = RaceSim(track)
    state, info = sim.reset(s0=0.0)
    ctrl.reset(track)
    g = []
    while not info.done:
        steer, speed = ctrl.act(state)
        state, info = sim.step(steer, speed)
        if state.v > 1.0:
            v = state.v / np.cos(state.beta)  # the gym reports v * cos(beta)
            u = np.array([pid_steer(steer, state.steer, P["sv_max"]), pid_accl(speed, v, P["a_max"], P["v_max"], P["v_min"])])
            x = np.array([state.x, state.y, state.steer, v, state.yaw, state.yaw_rate, state.beta])
            f = dyn(x, u, *(P[k] for k in KEYS))
            g.append(abs(v * (f[6] + state.yaw_rate)) / 9.81)
    sim.close()
    g = np.array(g)
    row = {"controller": name, "tyres": "gym" if tyre is None else "1.5 ceiling, sliding, friction circle",
           "track": track_name, "completed": bool(info.lap_complete), "lap_time": round(float(info.t), 2), "steps": len(g),
           "p50": np.percentile(g, 50), "p95": np.percentile(g, 95), "max": g.max(), "share_over_1.05g": (g > 1.05).mean()}
    return row | {f"h{e:.1f}": int(n) for e, n in zip(EDGES[:-1], np.histogram(g, EDGES)[0])}


def main():
    jobs = [(j, t) for j in JOBS for t in ("aut", "esp", "gbr", "mco")]
    with ProcessPoolExecutor(4) as ex:
        df = pd.DataFrame(ex.map(lap, jobs))
    out = REPO_ROOT / "results" / "lateral_accel.csv"
    df.round(4).to_csv(out, index=False)
    print(df.iloc[:, :10].round(2).to_string())


if __name__ == "__main__":
    main()
