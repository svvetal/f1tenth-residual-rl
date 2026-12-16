"""Stage 3: crashes, lap time and interventions with and without the safety filter.

    python scripts/evaluate_safety.py runs/sac_residual_tunedbase_s0 runs/sac_residual_tunedbase_filter_s0
    python scripts/evaluate_safety.py runs/* --mu-scale 0.85      # tyres 15% worse than the filter's model

Each controller runs ``--trials`` random standing-start laps per map (seed 12345, as in
Stages 1 and 2) twice: raw, and wrapped in ``SafetyFilter``. Two references are always
included: the tuned Pure Pursuit, and a "reckless" Pure Pursuit (3 g steering speed
cap) that crashes without the filter. Writes ``results/<prefix>_laps.csv`` and
``results/<prefix>.md``.
"""

import argparse
import copy
import pathlib
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.safety import FilteredController
from f1tenth_rl.sim import RaceSim, SimConfig
from f1tenth_rl.track import REPO_ROOT, Track

TRACKS = ["aut", "esp", "gbr", "mco"]
REFS = {
    "pure_pursuit_tuned": {"speed_scale": 2.0, "friction_limit": 1.5},
    "pure_pursuit_reckless": {"speed_scale": 2.0, "friction_limit": 3.0},
}


def make_controller(ref: str, ckpt: str):
    if ref in REFS:
        c = PurePursuit(PurePursuitConfig(**REFS[ref]))
        c.name = ref
        return c
    from f1tenth_rl.rl import PolicyController

    return PolicyController.load(ref, checkpoint=ckpt)


def _job(a):
    ref, track_name, filt, trials, seed, ckpt, mu_scale = a
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    ctrl = make_controller(ref, ckpt)
    base_name = ctrl.name
    if filt:
        ctrl = FilteredController(ctrl)  # the filter keeps the NOMINAL model, whatever mu_scale is
    cfg = SimConfig()
    cfg.params = copy.deepcopy(cfg.params)
    cfg.params["mu"] *= mu_scale
    track = Track(track_name)
    sim = RaceSim(track, cfg, seed=seed)
    starts = np.random.default_rng(seed).uniform(0.0, track.length, size=trials)
    rows = []
    for i, s0 in enumerate(starts):
        r = run_lap(sim, ctrl, float(s0), trial=i)
        row = r.row()
        row.update(method=base_name, filter=filt, mu_scale=mu_scale,
                   intervention_rate=float(np.mean(ctrl.interventions)) if filt else 0.0)
        rows.append(row)
    sim.close()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=pathlib.Path)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--checkpoint", default="best_model.zip")
    p.add_argument("--mu-scale", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--prefix", default=None)
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results")
    args = p.parse_args()
    prefix = args.prefix or ("stage3" if args.mu_scale == 1.0 else f"stage3_mu{args.mu_scale:g}")

    refs = list(REFS) + [str(r) for r in args.runs if (r / args.checkpoint).exists()]
    jobs = [(r, t, f, args.trials, args.seed, args.checkpoint, args.mu_scale)
            for r in refs for t in TRACKS for f in (False, True)]
    with ProcessPoolExecutor(args.workers) as ex:
        laps = pd.DataFrame([row for rows in ex.map(_job, jobs) for row in rows])
    laps.to_csv(args.out / f"{prefix}_laps.csv", index=False)

    header = (f"Friction = {args.mu_scale:g} x nominal (the filter always uses the nominal model). "
              f"{args.trials} random-start laps per map.")
    lines = [header, "",
             "| Controller | filter | crashes | " + " | ".join(t.upper() for t in TRACKS) + " | interventions |",
             "|---|---|---|" + "---|" * len(TRACKS) + "---|"]
    for (m, f), g in laps.groupby(["method", "filter"], sort=False):
        cells = []
        for t in TRACKS:
            gt = g[g.track == t]
            times = gt.lap_time[gt.completed]
            cells.append("DNF" if times.empty else f"{times.mean():.2f}" +
                         ("" if gt.completed.all() else f" ({gt.completed.mean():.0%})"))
        iv = f"{100 * g.intervention_rate.mean():.1f}% of steps" if f else ""
        lines.append(f"| {m} | {'yes' if f else 'no'} | {int(g.collision.sum())}/{len(g)} | " + " | ".join(cells)
                     + f" | {iv} |")
    table = "\n".join(lines)
    (args.out / f"{prefix}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
