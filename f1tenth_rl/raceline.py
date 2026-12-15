"""Offline raceline generation: minimum-curvature path + friction-limited speed profile.

This follows the classical pipeline of Heilmeier et al. (2019), "Minimum curvature
trajectory planning and control for an autonomous race car", using the TUM
``trajectory_planning_helpers`` package, with the same settings as the Unifying
F1TENTH benchmark (Evans et al., 2024, arXiv:2402.18558) so lap times can be
compared directly.

1. The lateral offset ``alpha_i`` of every centerline point along its normal is
   chosen by a QP that minimises the summed squared curvature of the cubic
   spline through the shifted points, subject to ``-w_right + m <= alpha_i <= w_left - m``.
2. A forward/backward pass over the resulting path gives the fastest speed
   profile that respects a friction-scaled g-g diagram and a top speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trajectory_planning_helpers as tph

from .track import Raceline, Track


@dataclass
class RacelineConfig:
    mu: float = 0.9  # friction scaling applied to the g-g limits
    a_lat_max: float = 8.5  # m/s^2, before mu scaling
    a_long_max: float = 8.5  # m/s^2, before mu scaling
    v_max: float = 8.0  # m/s
    vehicle_mass: float = 3.71  # kg (only used by the drag term, which is zero here)
    safety_margin: float = 0.55  # m kept free on each side (half of a 1.1 m "virtual" width)
    kappa_bound: float = 1.0  # 1/m, curvature limit inside the QP
    step: float = 0.2  # m, spacing of the output raceline


def _tph_heading(path: np.ndarray, closed: bool = True):
    """Heading (tph convention: north = 0) and curvature of a closed path."""
    el = np.linalg.norm(np.diff(np.vstack([path, path[:1]]), axis=0), axis=1)
    psi, kappa = tph.calc_head_curv_num.calc_head_curv_num(path, el, closed)
    return psi, kappa, el


def normals_cross(ref: np.ndarray, nvecs: np.ndarray, w_r: np.ndarray, w_l: np.ndarray, window: int = 20) -> bool:
    """True if any two normal segments within ``window`` points of each other intersect.

    Crossing normals make the QP's lateral-offset parametrisation ambiguous.
    (Re-implemented here because tph's version uses 2-D ``np.cross``, removed in NumPy 2.)
    """
    a = ref + nvecs * w_r[:, None]  # right end
    b = ref - nvecs * w_l[:, None]  # left end
    n = len(ref)

    def cross2(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    for k in range(1, window + 1):
        j = (np.arange(n) + k) % n
        r, q = b - a, b[j] - a[j]
        denom = cross2(r, q)
        ok = np.abs(denom) > 1e-12
        qp = a[j] - a
        t = np.where(ok, cross2(qp, q) / np.where(ok, denom, 1.0), -1.0)
        u = np.where(ok, cross2(qp, r) / np.where(ok, denom, 1.0), -1.0)
        if np.any(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
            return True
    return False


def min_curvature_path(track: Track, cfg: RacelineConfig) -> np.ndarray:
    """Return the minimum-curvature path as an (M, 2) array (not closed)."""
    ref = track.centerline.xy.copy()
    w_r = track.w_right - cfg.safety_margin
    w_l = track.w_left - cfg.safety_margin
    if np.any(w_r <= 0) or np.any(w_l <= 0):
        raise ValueError("Safety margin is wider than the track at some points.")

    psi, _, el = _tph_heading(ref)
    nvecs = tph.calc_normal_vectors.calc_normal_vectors(psi)  # point to the right
    reftrack = np.column_stack([ref, w_r, w_l])

    if normals_cross(ref, nvecs, w_r, w_l):
        raise ValueError(
            f"Normals of the {track.name} centerline cross within the track width; smooth the centerline first."
        )

    path_cl = np.vstack([ref, ref[:1]])
    _, _, A, _ = tph.calc_splines.calc_splines(path=path_cl, el_lengths=el)

    alpha, _ = tph.opt_min_curv.opt_min_curv(
        reftrack=reftrack,
        normvectors=nvecs,
        A=A,
        kappa_bound=cfg.kappa_bound,
        w_veh=0.0,
        print_debug=False,
        closed=True,
    )
    raceline, *_ = tph.create_raceline.create_raceline(
        refline=ref, normvectors=nvecs, alpha=alpha, stepsize_interp=cfg.step
    )
    return raceline


def speed_profile(path: np.ndarray, cfg: RacelineConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Friction-limited speed and acceleration profile on a closed path.

    Returns ``(vx, ax, kappa)``.
    """
    _, kappa, el = _tph_heading(path)
    ggv = np.array([[0.0, cfg.a_long_max, cfg.a_lat_max], [cfg.v_max, cfg.a_long_max, cfg.a_lat_max]])
    ax_machine = np.array([[0.0, cfg.a_long_max], [cfg.v_max, cfg.a_long_max]])
    vx = tph.calc_vel_profile.calc_vel_profile(
        ax_max_machines=ax_machine,
        kappa=kappa,
        el_lengths=el,
        closed=True,
        drag_coeff=0.0,
        m_veh=cfg.vehicle_mass,
        ggv=ggv,
        mu=cfg.mu * np.ones(len(path)),
        v_max=cfg.v_max,
    )
    ax = tph.calc_ax_profile.calc_ax_profile(vx_profile=np.append(vx, vx[0]), el_lengths=el, eq_length_output=False)
    return vx, ax, kappa


def generate_raceline(track: Track, cfg: RacelineConfig | None = None) -> Raceline:
    cfg = cfg or RacelineConfig()
    path = min_curvature_path(track, cfg)
    if np.linalg.norm(path[0] - path[-1]) < 1e-6:
        path = path[:-1]
    vx, ax, _ = speed_profile(path, cfg)
    return Raceline(xy=path, vx=vx, ax=ax)


def centerline_reference(track: Track, cfg: RacelineConfig | None = None) -> Raceline:
    """The centerline with a speed profile: a weaker reference used for ablations."""
    cfg = cfg or RacelineConfig()
    path = track.centerline.xy
    vx, ax, _ = speed_profile(path, cfg)
    return Raceline(xy=path, vx=vx, ax=ax)
