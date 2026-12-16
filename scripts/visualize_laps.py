"""Lap figures and "ghost race" animations comparing controllers on one track.

    python scripts/visualize_laps.py --track gbr --start 0 \\
        pp pp_tuned results/models/sac_residual_s1 results/models/sac_residual_tunedbase_filter_s1+filter

Controller specs: ``pp`` (Stage 1 Pure Pursuit), ``pp_tuned``, ``pp_reckless``, or a run
directory; append ``+filter`` to wrap any of them in the Stage 3 safety filter, and
``@final`` to a run directory to use ``final_model.zip`` instead of ``best_model.zip``.

Writes ``results/figures/<prefix>_<track>.png`` (racing line coloured by speed for every
controller, plus speed along the lap) and ``results/figures/<prefix>_<track>.gif`` (all
cars released from the same standing start; a cross marks a crash).
"""

import argparse
import pathlib
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.safety import FilteredController
from f1tenth_rl.sim import Conditions, RaceSim
from f1tenth_rl.track import REPO_ROOT, Track

PP_SPECS = {
    "pp": ("Pure Pursuit (Stage 1)", {}),
    "pp_tuned": ("Pure Pursuit (tuned)", {"speed_scale": 2.0, "friction_limit": 1.5}),
    "pp_reckless": ("Pure Pursuit (reckless)", {"speed_scale": 2.0, "friction_limit": 3.0}),
}
COLORS = ["#4C72B0", "#8C8C8C", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def build(spec: str):
    filt = spec.endswith("+filter")
    spec = spec.removesuffix("+filter")
    ckpt = "best_model.zip"
    if spec.endswith("@final"):
        spec, ckpt = spec.removesuffix("@final"), "final_model.zip"
    if spec in PP_SPECS:
        label, kw = PP_SPECS[spec]
        ctrl = PurePursuit(PurePursuitConfig(**kw))
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(spec, checkpoint=ckpt)
        label = pathlib.Path(spec).name + (" (final)" if ckpt.startswith("final") else "")
    if filt:
        ctrl = FilteredController(ctrl)
        label += " + filter"
    return ctrl, label


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("controllers", nargs="+")
    p.add_argument("--track", default="gbr")
    p.add_argument("--start", type=float, default=0.0, help="start arclength on the centerline [m]")
    p.add_argument("--prefix", default="lap")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--frame-step", type=int, default=2, help="sim steps per animation frame")
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--mu-scale", type=float, default=1.0, help="Stage 4 condition: tyre friction multiplier")
    p.add_argument("--delay", type=int, default=0, help="Stage 4 condition: extra delay in control steps")
    p.add_argument("--noise", action="store_true", help="Stage 4 condition: high LiDAR / odometry noise")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    out_dir = REPO_ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    track = Track(args.track)
    sim = RaceSim(track)
    cond = Conditions(mu_scale=args.mu_scale, delay_steps=args.delay,
                      scan_noise=0.05 if args.noise else 0.0, odom_noise=0.2 if args.noise else 0.0)
    sim.set_conditions(cond)
    laps = []
    for spec in args.controllers:
        ctrl, label = build(spec)
        if hasattr(ctrl, "conditions"):
            ctrl.conditions = cond
        res = run_lap(sim, ctrl, start_s=args.start, record=True)
        iv = np.array(getattr(ctrl, "interventions", []), dtype=bool)
        laps.append((label, res, iv))
        status = f"{res.lap_time:.2f} s" if res.completed else ("CRASH" if res.collision else "DNF")
        print(f"{label:45s} {status}" + (f"  interventions {iv.mean():.1%}" if iv.size else ""))
    sim.close()

    left, right = track.boundaries()

    def draw_track(ax):
        for b in (left, right):
            ax.plot(*np.vstack([b, b[:1]]).T, color="0.3", lw=0.8)
        ax.set_aspect("equal")
        ax.axis("off")

    # ---------------------------------------------------------------- figure
    n = len(laps)
    fig = plt.figure(figsize=(3.6 * n, 6.2))
    gs = fig.add_gridspec(2, n, height_ratios=[3, 1.6])
    norm = plt.Normalize(2.0, 8.0)
    for k, (label, res, iv) in enumerate(laps):
        ax = fig.add_subplot(gs[0, k])
        draw_track(ax)
        xy, v = res.trajectory[:, 1:3], res.trajectory[:, 4]
        segs = np.stack([xy[:-1], xy[1:]], axis=1)
        lc = LineCollection(segs, cmap="viridis", norm=norm, linewidth=2.2)
        lc.set_array(0.5 * (v[:-1] + v[1:]))
        ax.add_collection(lc)
        if iv.size:
            m = iv[: len(xy)]
            ax.scatter(xy[: len(m)][m, 0], xy[: len(m)][m, 1], s=9, color="#C44E52", zorder=3,
                       label="filter intervened")
            ax.legend(loc="lower left", fontsize=7, frameon=False)
        if res.collision:
            ax.plot(*xy[-1], "x", color="red", ms=14, mew=3)
        status = f"{res.lap_time:.2f} s" if res.completed else "crashed"
        ax.set_title(f"{label}\n{status}", fontsize=9)
    cax = fig.add_axes([0.92, 0.45, 0.01, 0.35])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax, label="speed [m/s]")
    ax = fig.add_subplot(gs[1, :])
    for k, (label, res, _) in enumerate(laps):
        tr = res.trajectory
        hint, s_prev, dist, ds = None, None, 0.0, []
        for x, y in tr[:, 1:3]:
            s, _, hint = track.centerline.project(np.array([x, y]), hint)
            if s_prev is not None:
                dist += (s - s_prev + track.length / 2) % track.length - track.length / 2
            s_prev = s
            ds.append(dist)
        ax.plot(ds, tr[:, 4], color=COLORS[k % len(COLORS)], lw=1.2, label=label)
    ax.set_xlabel("distance along the track [m]")
    ax.set_ylabel("speed [m/s]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=min(n, 4))
    extra = "" if cond == Conditions() else (f" | friction x{cond.mu_scale:g}, +{40 * cond.delay_steps} ms delay"
                                             + (", noisy sensors" if args.noise else ""))
    fig.suptitle(f"{args.track.upper()}: one lap from a standing start at s = {args.start:.0f} m{extra}", fontsize=12)
    fig.subplots_adjust(left=0.04, right=0.9, top=0.88, bottom=0.08, hspace=0.25)
    png = out_dir / f"{args.prefix}_{args.track}.png"
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print("wrote", png)
    if args.no_gif:
        return

    # ------------------------------------------------------------- animation
    T = max(len(r.trajectory) for _, r, _ in laps)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=100)
    draw_track(ax)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.93)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    L, W = 0.58, 0.31
    box = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2], [L / 2, W / 2]]) * 2.2
    artists = []
    for k, (label, _, _) in enumerate(laps):
        (car,) = ax.plot([], [], color=COLORS[k % len(COLORS)], lw=2.0, label=label, animated=True)
        (trail,) = ax.plot([], [], color=COLORS[k % len(COLORS)], lw=1.0, alpha=0.6, animated=True)
        (cross,) = ax.plot([], [], "x", color="red", ms=12, mew=3, animated=True)
        artists.append((car, trail, cross))
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=7, ncol=2, frameon=False)
    title = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=10, animated=True)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    frames = []
    for t in range(0, T, args.frame_step):
        fig.canvas.restore_region(background)
        for (car, trail, cross), (_, res, _) in zip(artists, laps):
            tr = res.trajectory
            i = min(t, len(tr) - 1)
            x, y, yaw = tr[i, 1], tr[i, 2], tr[i, 3]
            c, s = np.cos(yaw), np.sin(yaw)
            pts = box @ np.array([[c, s], [-s, c]]) + [x, y]
            car.set_data(pts[:, 0], pts[:, 1])
            j0 = max(0, i - 25)
            trail.set_data(tr[j0:i + 1, 1], tr[j0:i + 1, 2])
            cross.set_data([x], [y]) if (res.collision and t >= len(tr) - 1) else cross.set_data([], [])
            for a in (trail, car, cross):
                ax.draw_artist(a)
        title.set_text(f"t = {min(t, T - 1) * 0.04:5.2f} s")
        ax.draw_artist(title)
        fig.canvas.blit(fig.bbox)
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(buf.copy()).quantize(colors=64, method=Image.Quantize.FASTOCTREE))
    del leg
    plt.close(fig)
    gif = out_dir / f"{args.prefix}_{args.track}.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:] + [frames[-1]] * 20,
                   duration=int(1000 * args.frame_step / args.fps), loop=0)
    print("wrote", gif, f"({len(frames)} frames, {gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
