import warnings

import numpy as np
import pytest

from f1tenth_rl.controllers import KinematicMPC, PurePursuit
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.sim import RaceSim
from f1tenth_rl.track import Track


@pytest.fixture(scope="module")
def sim():
    s = RaceSim(Track("aut"), seed=0)
    yield s
    s.close()


@pytest.mark.parametrize("controller_cls", [PurePursuit, KinematicMPC])
def test_completes_a_lap_without_collision(sim, controller_cls):
    warnings.filterwarnings("ignore")
    res = run_lap(sim, controller_cls(), start_s=10.0)
    assert res.completed and not res.collision
    assert 15.0 < res.lap_time < 20.0
    assert res.mean_abs_lat_error < 0.2


def test_sim_detects_wall_collision(sim):
    sim.reset(s0=5.0)
    info = None
    for _ in range(200):  # full left lock at speed -> into the wall
        _, info = sim.step(0.4, 4.0)
        if info.done:
            break
    assert info.collision


def test_progress_is_monotone_on_a_lap(sim):
    state, info = sim.reset(s0=50.0)
    pp = PurePursuit()
    pp.reset(sim.track)
    prog = [info.progress]
    while not info.done:
        state, info = sim.step(*pp.act(state))
        prog.append(info.progress)
    assert np.all(np.diff(prog) >= -1e-9)
    assert info.lap_complete
