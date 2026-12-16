"""Stages 4 and 5: how each policy holds up when the simulator differs from nominal.

    python scripts/evaluate_robustness.py results/models/sac_residual_dr_s0 results/models/sac_residual_dr_h4_s0 ...
    python scripts/evaluate_robustness.py RUNS --conditions unseen --prefix stage5_unseen --filter
    python scripts/evaluate_robustness.py RUNS --conditions stress --prefix stage5_stress

Every controller runs ``--trials`` random standing-start laps per map under each test
condition of the chosen set (``CONDITION_SETS``): ``stage4`` = friction, extra actuation
delay and sensor noise, some outside the training range of ``env.DR_RANGES``;
``unseen`` = held-out tracks from ``scripts/fetch_unseen_tracks.py``; ``stress`` =
perturbations never randomised in training (steering offset, motor gain, payload,
LiDAR dropout). Privileged teachers are given the true Stage 4 conditions.
Writes ``results/<prefix>_laps.csv`` and ``results/<prefix>.md`` (completion rate and
mean lap time of finished laps per condition).
"""

import argparse
import pathlib
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.sim import Conditions, RaceSim
from f1tenth_rl.track import REPO_ROOT, Track

TRACKS = ["aut", "esp", "gbr", "mco"]
UNSEEN_TRACKS = ["budapest", "hockenheim", "monza", "oschersleben"]
# (label, conditions, inside the training range?)
STAGE4 = [
    ("nominal", Conditions(), True),
    ("mu 0.8", Conditions(mu_scale=0.8), True),
    ("mu 0.65", Conditions(mu_scale=0.65), True),
    ("mu 0.5", Conditions(mu_scale=0.5), False),
    ("delay 40 ms", Conditions(delay_steps=1), True),
    ("delay 80 ms", Conditions(delay_steps=2), True),
    ("delay 120 ms", Conditions(delay_steps=3), False),
    ("noise high", Conditions(scan_noise=0.05, odom_noise=0.2), True),
    ("mu 0.7 + 80 ms + noise", Conditions(mu_scale=0.7, delay_steps=2, scan_noise=0.05, odom_noise=0.2), True),
]
UNSEEN = [
    ("nominal", Conditions(), True),
    ("mu 0.8 + 40 ms", Conditions(mu_scale=0.8, delay_steps=1), True),
]
STRESS = [
    ("nominal", Conditions(), True),
    ("steer offset 1°", Conditions(steer_bias=0.0175), False),
    ("steer offset 3°", Conditions(steer_bias=0.0524), False),
    ("motor gain 0.85", Conditions(speed_gain=0.85), False),
    ("motor gain 1.1", Conditions(speed_gain=1.1), False),
    ("payload +30%", Conditions(mass_scale=1.3), False),
    ("LiDAR dropout 30%", Conditions(scan_dropout=0.3), False),
    ("payload +30% + mu 0.8 + 1°", Conditions(mass_scale=1.3, mu_scale=0.8, steer_bias=0.0175), False),
]
CONDITION_SETS = {"stage4": (STAGE4, TRACKS), "unseen": (UNSEEN, UNSEEN_TRACKS), "stress": (STRESS, TRACKS)}
REFS = {"pure_pursuit": {}, "pure_pursuit_tuned": {"speed_scale": 2.0, "friction_limit": 1.5}}


def _job(a):
    ref, set_name, ci, trials, seed, filt = a
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    conditions, tracks = CONDITION_SETS[set_name]
    label, cond, in_range = conditions[ci]
    if ref in REFS:
        ctrl = PurePursuit(PurePursuitConfig(**REFS[ref]))
        ctrl.name = ref
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(ref)
        # only read by privileged teachers, which see the Stage 4 factors alone
        ctrl.conditions = Conditions(cond.mu_scale, cond.delay_steps, cond.scan_noise, cond.odom_noise)
    name = ctrl.name
    if filt:
        from f1tenth_rl.safety import FilteredController

        ctrl = FilteredController(ctrl)
        name += "+filter"
    rows = []
    for track_name in tracks:
        track = Track(track_name)
        sim = RaceSim(track, seed=seed)
        sim.set_conditions(cond)
        starts = np.random.default_rng(seed).uniform(0.0, track.length, size=trials)
        for i, s0 in enumerate(starts):
            r = run_lap(sim, ctrl, float(s0), trial=i).row()
            r.update(method=name, condition=label, in_range=in_range)
            rows.append(r)
        sim.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=pathlib.Path)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--filter", action="store_true", help="also evaluate every controller with the safety filter")
    p.add_argument("--conditions", choices=sorted(CONDITION_SETS), default="stage4")
    p.add_argument("--no-refs", action="store_true", help="skip the Pure Pursuit references")
    p.add_argument("--prefix", default="stage4")
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results")
    args = p.parse_args()

    conditions, tracks = CONDITION_SETS[args.conditions]
    refs = ([] if args.no_refs else list(REFS)) + [str(r) for r in args.runs]
    filts = (False, True) if args.filter else (False,)
    jobs = [(r, args.conditions, ci, args.trials, args.seed, f) for r in refs for f in filts
            for ci in range(len(conditions))]
    with ProcessPoolExecutor(args.workers) as ex:
        laps = pd.DataFrame([row for rows in ex.map(_job, jobs) for row in rows])
    laps.to_csv(args.out / f"{args.prefix}_laps.csv", index=False)

    # relative lap time: per track, divided by nominal Stage 1 Pure Pursuit
    pp_nom = laps[(laps.method == "pure_pursuit") & (laps.condition == "nominal")].groupby("track").lap_time.mean()
    laps["rel"] = laps.lap_time / laps.track.map(pp_nom)
    labels = [c[0] for c in conditions]
    lines = ["Cell = laps finished (of " + f"{args.trials * len(tracks)}) / mean lap time of finished laps relative to "
             "nominal Stage 1 Pure Pursuit (lower is faster). * = outside the training range.", "",
             "| Controller | " + " | ".join(lbl + ("" if conditions[i][2] else " *") for i, lbl in enumerate(labels))
             + " |", "|---|" + "---|" * len(labels)]
    for m, g in laps.groupby("method", sort=False):
        cells = []
        for lbl in labels:
            gc = g[g.condition == lbl]
            fin = int(gc.completed.sum())
            rel = gc.rel[gc.completed].mean()
            cells.append(f"{fin}/{len(gc)}" + ("" if np.isnan(rel) else f" · {rel:.3f}"))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (args.out / f"{args.prefix}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
