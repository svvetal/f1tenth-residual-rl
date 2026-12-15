"""Figures for the README: racelines on each map and a PP vs MPC lap on one map.

    python scripts/plot_baselines.py            # writes results/racelines.png, results/lap_<track>.png
"""

import argparse
import pathlib
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from f1tenth_rl.controllers import KinematicMPC, PurePursuit
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.sim import RaceSim
from f1tenth_rl.track import REPO_ROOT, Track


def _speed_line(ax, xy, v, vmin, vmax, lw=2.0):
    pts = np.vstack([xy, xy[:1]])
    vv = np.append(v, v[0])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(vmin, vmax), linewidth=lw)
    lc.set_array(0.5 * (vv[:-1] + vv[1:]))
    ax.add_collection(lc)
    return lc


def plot_racelines(tracks, out):
    fig, axes = plt.subplots(1, len(tracks), figsize=(4.2 * len(tracks), 4.4))
    for ax, name in zip(np.atleast_1d(axes), tracks):
        t = Track(name)
        left, right = t.boundaries()
        for b in (left, right):
            ax.plot(*np.vstack([b, b[:1]]).T, color="0.35", lw=0.8)
        lc = _speed_line(ax, t.raceline.xy, t.raceline.vx, 3.0, 8.0)
        ax.set_title(f"{name.upper()}  planned {t.raceline.lap_time():.2f} s", fontsize=11)
        ax.set_aspect("equal")
        ax.axis("off")
    cb = fig.colorbar(lc, ax=axes, shrink=0.7, pad=0.01)
    cb.set_label("planned speed [m/s]")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_lap(track_name, out, start_s=0.0):
    warnings.filterwarnings("ignore")
    t = Track(track_name)
    sim = RaceSim(t)
    laps = {c.name: run_lap(sim, c, start_s=start_s, record=True) for c in (PurePursuit(), KinematicMPC())}
    sim.close()

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    s_rl = []
    for name, lap in laps.items():
        tr = lap.trajectory
        ax0.plot(tr[:, 0], tr[:, 4], label=f"{name} ({lap.lap_time:.2f} s)")
        hint = None
        d = []
        for x, y in tr[:, 1:3]:
            _, di, hint = t.raceline.project(np.array([x, y]), hint)
            d.append(di)
        ax1.plot(tr[:, 0], d, label=name)
        s_rl.append(tr)
    ax0.set_ylabel("speed [m/s]")
    ax0.legend()
    ax1.set_ylabel("offset from raceline [m]")
    ax1.set_xlabel("time [s]")
    ax1.axhline(0, color="0.5", lw=0.6)
    fig.suptitle(f"{track_name.upper()}: one lap from a standing start")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", default=["aut", "esp", "gbr", "mco"])
    p.add_argument("--lap-track", default="aut")
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plot_racelines(args.tracks, args.out / "racelines.png")
    plot_lap(args.lap_track, args.out / f"lap_{args.lap_track}.png")


if __name__ == "__main__":
    main()
