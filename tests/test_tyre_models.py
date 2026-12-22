import numpy as np
import pytest

from f1tenth_rl.sim import VEHICLE_PARAMS
from f1tenth_rl.tyre_models import TyreModel, make_dynamics, use_tyre_model

P = VEHICLE_PARAMS
ARGS = tuple(P[k] for k in ["mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I", "s_min", "s_max", "sv_min",
                            "sv_max", "v_switch", "a_max", "v_min", "v_max"])


def _linear():
    from f1tenth_gym.envs import dynamic_models as dm

    from f1tenth_rl import tyre_models

    return tyre_models._ORIGINAL_ST or dm.vehicle_dynamics_st


def test_small_slip_matches_linear_tyres():
    f_tm = make_dynamics(TyreModel())
    x = np.array([0.0, 0.0, 0.01, 5.0, 0.0, 0.05, 0.002])
    u = np.array([0.0, 0.0])
    np.testing.assert_allclose(f_tm(x, u, *ARGS), _linear()(x, u, *ARGS), rtol=0.03, atol=2e-3)


def test_force_capped_at_grip_ceiling():
    f_tm = make_dynamics(TyreModel(D=1.0))
    big = np.array([0.0, 0.0, 0.4, 6.0, 0.0, 0.0, 0.0])  # 0.4 rad front slip, rear 0
    bigger = big.copy()
    bigger[2] = 0.41
    u = np.array([0.0, 0.0])
    lin = _linear()(big, u, *ARGS)[5]
    a, b = f_tm(big, u, *ARGS)[5], f_tm(bigger, u, *ARGS)[5]
    assert 0 < a < 0.75 * lin
    assert abs(b - a) / a < 0.02  # saturated: almost no extra force


def test_patch_changes_simulated_lap():
    from f1tenth_rl.controllers import PurePursuit
    from f1tenth_rl.evaluation import run_lap
    from f1tenth_rl.sim import RaceSim
    from f1tenth_rl.track import Track

    track = Track("aut")
    times = []
    for tm in (None, TyreModel(D=1.0)):
        use_tyre_model(tm)
        sim = RaceSim(track, seed=0)
        times.append(run_lap(sim, PurePursuit(), 0.0).row())
        sim.close()
    use_tyre_model(None)
    assert times[0]["completed"]
    assert times[0] != pytest.approx(times[1])


def test_grip_aware_filter_predicts_the_saturating_car():
    from f1tenth_rl.controllers import PurePursuit
    from f1tenth_rl.safety import SafetyFilter, SafetyFilterConfig
    from f1tenth_rl.sim import RaceSim
    from f1tenth_rl.track import Track

    tyre, track = TyreModel(D=1.25), Track("aut")
    use_tyre_model(tyre)
    sim, pp = RaceSim(track, seed=0), PurePursuit()
    state, _ = sim.reset(s0=0.0)
    pp.reset(track)
    aware, linear = (SafetyFilter(track, SafetyFilterConfig(tyre=t)) for t in (tyre, None))
    errors = []
    for _ in range(150):  # through the first corner
        cmd = pp.act(state)
        for f in (aware, linear):
            f.filter(state, cmd)
            f.min_clearance(state, cmd, record=True)
            f._prev_steer = cmd[0]
        state, _ = sim.step(*cmd)
        errors.append([np.linalg.norm(f.last_rollout[0, :2] - state.pose[:2]) for f in (aware, linear)])
    sim.close()
    use_tyre_model(None)
    aware_err, linear_err = np.max(errors, axis=0)
    assert aware_err < 1e-3
    assert linear_err > aware_err
