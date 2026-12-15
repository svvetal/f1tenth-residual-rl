import numpy as np

from f1tenth_rl.raceline import RacelineConfig, _tph_heading, centerline_reference, generate_raceline
from f1tenth_rl.track import Track


def test_min_curvature_beats_centerline():
    t = Track("aut")
    cfg = RacelineConfig()
    rl = generate_raceline(t, cfg)
    cl = centerline_reference(t, cfg)
    assert np.sum(rl.kappa**2) < np.sum(cl.kappa**2)
    assert rl.lap_time() < cl.lap_time()


def test_speed_profile_respects_limits():
    cfg = RacelineConfig()
    rl = generate_raceline(Track("aut"), cfg)
    assert rl.vx.max() <= cfg.v_max + 1e-6
    # the profile is defined on tph's (smoothed, 2 m stencil) curvature estimate
    _, kappa, _ = _tph_heading(rl.xy)
    a_lat = rl.vx**2 * np.abs(kappa)
    assert a_lat.max() <= cfg.mu * cfg.a_lat_max * 1.01
