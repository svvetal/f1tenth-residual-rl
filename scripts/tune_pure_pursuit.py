"""Grid-search a stronger Pure Pursuit baseline for the Stage 2 comparison.

The Stage 1 racelines use the benchmark's conservative speed profile (mu = 0.9,
8.5 m/s^2), while the simulated tyres have more grip. A residual policy can learn to
use that spare grip, so "residual beats Pure Pursuit" alone would overstate what RL
adds. This script tunes Pure Pursuit's two speed knobs on the same tracks, under the
same 8 m/s top speed, and keeps the fastest setting that finishes every lap:

* ``speed_scale``: multiplies the raceline speed profile,
* ``friction_limit``: lateral g used to cap speed from the current steering angle.

    python scripts/tune_pure_pursuit.py            # writes results/pp_tuning.csv

The winner is evaluated with the full protocol by ``scripts/evaluate_rl.py`` as
``pure_pursuit_tuned``.
"""

import argparse
import itertools
import pathlib
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import evaluate, summarise
from f1tenth_rl.rl.callbacks import PP_LAP
from f1tenth_rl.track import REPO_ROOT, Track

SCALES = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
FRICTION = [1.2, 1.35, 1.5, 1.65, 1.8]


def _job(a):
    scale, fl, track, trials, seed = a
    warnings.filterwarnings("ignore")
    s = summarise(evaluate(PurePursuit(PurePursuitConfig(speed_scale=scale, friction_limit=fl)), Track(track),
                           n_trials=trials, seed=seed))
    return {"speed_scale": scale, "friction_limit": fl, "track": track,
            "lap_time_mean": s["lap_time_mean"], "completion_rate": s["completion_rate"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", nargs="+", default=["aut", "esp", "gbr", "mco"])
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--seed", type=int, default=777)  # same starts as the training-time evaluation
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results" / "pp_tuning.csv")
    args = p.parse_args()

    jobs = [(s, f, t, args.trials, args.seed) for s, f in itertools.product(SCALES, FRICTION) for t in args.tracks]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(_job, jobs)))
    df["rel_pp"] = df["lap_time_mean"] / df["track"].map(PP_LAP)
    g = df.groupby(["speed_scale", "friction_limit"]).agg(
        completion=("completion_rate", "min"), rel_pp=("rel_pp", "mean")).reset_index()
    df.to_csv(args.out, index=False)
    ok = g[g["completion"] == 1.0].sort_values("rel_pp")
    print(g.pivot(index="speed_scale", columns="friction_limit", values="rel_pp").round(4))
    best = ok.iloc[0]
    print(f"best safe setting: speed_scale={best.speed_scale} friction_limit={best.friction_limit} "
          f"-> {best.rel_pp:.4f} x Stage 1 Pure Pursuit time")
    print(df[(df.speed_scale == best.speed_scale) & (df.friction_limit == best.friction_limit)]
          .to_string(index=False))
    return best


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
