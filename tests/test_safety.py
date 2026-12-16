import numpy as np

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.safety import FilteredController, SafetyFilter
from f1tenth_rl.sim import RaceSim, VehicleState
from f1tenth_rl.track import Track


def test_filter_passes_safe_command_and_blocks_wall_dive():
    tr = Track("aut")
    f = SafetyFilter(tr)
    pose = tr.raceline.pose_at(10.0)
    st = VehicleState(x=pose[0], y=pose[1], yaw=pose[2], v=3.0, yaw_rate=0.0, beta=0.0, steer=0.0)
    safe_cmd = f.backup.act(st)
    assert f.filter(st, safe_cmd) == (safe_cmd, False)
    # full lock at top speed, held for half a second, cannot be recovered on a 2-3 m wide track
    f.cfg.commit_steps = 12
    _, intervened = f.filter(st, (0.4, 8.0))
    assert intervened


def test_filter_prevents_crashes_of_reckless_pure_pursuit():
    """Pure Pursuit with a 3 g steering speed cap crashes on AUT; the filter must save it."""
    tr = Track("aut")
    sim = RaceSim(tr, seed=0)
    reckless = PurePursuit(PurePursuitConfig(speed_scale=2.0, friction_limit=3.0))
    assert run_lap(sim, reckless, start_s=20.0).collision
    filtered = FilteredController(PurePursuit(PurePursuitConfig(speed_scale=2.0, friction_limit=3.0)))
    res = run_lap(sim, filtered, start_s=20.0)
    assert res.completed and not res.collision
    assert 0.0 < np.mean(filtered.interventions) < 0.5


def test_rollout_matches_simulator():
    """The filter's prediction must track the simulator over many steps (steering delay on every step)."""
    tr = Track("gbr")
    sim = RaceSim(tr, seed=0)
    st, _ = sim.reset(s0=10.0)
    pp = PurePursuit()
    pp.reset(tr)
    for _ in range(40):  # get up to speed on the raceline
        cmd = pp.act(st)
        st, info = sim.step(*cmd)
    assert st.v > 3.0 and not info.collision
    f = SafetyFilter(tr)
    f.cfg.commit_steps = 100  # hold one command for the whole horizon
    f.cfg.horizon = 0.4
    f._prev_steer = cmd[0]
    cmd = (cmd[0] + 0.05, st.v + 1.0)
    f.min_clearance(st, cmd, record=True)
    for k in range(10):
        st, _ = sim.step(*cmd)
        assert np.hypot(st.x - f.last_rollout[k, 0], st.y - f.last_rollout[k, 1]) < 1e-3  # metres
