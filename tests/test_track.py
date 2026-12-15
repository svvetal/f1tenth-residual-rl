import numpy as np
import pytest

from f1tenth_rl.track import Path2D, Track, available_tracks, wrap_angle


def circle(r=5.0, n=400):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def test_path_geometry_on_circle():
    p = Path2D(circle(5.0))
    assert p.length == pytest.approx(2 * np.pi * 5.0, rel=1e-3)
    assert np.allclose(p.kappa, 0.2, atol=1e-3)  # counter-clockwise -> positive curvature


def test_projection_sign_and_arclength():
    p = Path2D(circle(5.0))
    s, d, _ = p.project(np.array([4.0, 0.0]))  # inside a CCW circle = left of travel
    assert d == pytest.approx(1.0, abs=1e-2)
    assert s == pytest.approx(0.0, abs=0.1) or s == pytest.approx(p.length, abs=0.1)
    s2, d2, _ = p.project(np.array([0.0, 6.0]))
    assert d2 == pytest.approx(-1.0, abs=1e-2)
    assert s2 == pytest.approx(p.length / 4, abs=0.1)


def test_wrap_angle():
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)
    assert wrap_angle(0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("name", available_tracks())
def test_benchmark_maps_load(name):
    t = Track(name)
    assert t.length > 50
    assert t.raceline is not None, "run scripts/generate_racelines.py"
    # raceline stays inside the track with the safety margin
    for x, y in t.raceline.xy[::10]:
        _, d, _ = t.centerline.project(np.array([x, y]))
        assert -t.w_right.max() < d < t.w_left.max()
