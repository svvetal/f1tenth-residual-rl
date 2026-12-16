"""Stage 5 stress-test perturbations in the simulator."""

import numpy as np

from f1tenth_rl.sim import MAX_RANGE, Conditions, RaceSim
from f1tenth_rl.track import Track


def _drive(cond: Conditions, steer: float, speed: float, steps: int = 25):
    sim = RaceSim(Track("gbr"), seed=0)  # s=0 starts a long straight
    sim.set_conditions(cond)
    state, _ = sim.reset(s0=0.0)
    for _ in range(steps):
        state, _ = sim.step(steer, speed)
    sim.close()
    return state


def test_steer_bias_and_speed_gain_reach_the_car():
    nominal = _drive(Conditions(), 0.0, 3.0)
    biased = _drive(Conditions(steer_bias=0.05), 0.0, 3.0)
    assert abs(nominal.steer) < 1e-3 and abs(biased.steer - 0.05) < 0.02  # steering PID overshoots a little
    weak = _drive(Conditions(speed_gain=0.8), 0.0, 3.0, steps=75)
    assert abs(weak.v - 2.4) < 0.1


def test_payload_reaches_the_vehicle_model():
    sim = RaceSim(Track("gbr"), seed=0)
    sim.set_conditions(Conditions(mass_scale=1.5, mu_scale=0.8))
    p = sim.env.sim.agents[0].params
    assert abs(p["m"] - 1.5 * sim.cfg.params["m"]) < 1e-9 and abs(p["I"] - 1.5 * sim.cfg.params["I"]) < 1e-9
    assert abs(p["mu"] - 0.8 * sim.cfg.params["mu"]) < 1e-9
    sim.close()


def test_scan_dropout_returns_max_range():
    state = _drive(Conditions(scan_dropout=0.3), 0.0, 1.0, steps=1)
    frac = np.mean(state.scan >= MAX_RANGE - 1e-6)
    assert 0.2 < frac < 0.4
