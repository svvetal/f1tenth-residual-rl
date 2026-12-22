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

``--grip-limited`` repeats the search on the four saturating tyres that the Stage 7 policies
train on, over slower settings, so classical control and RL are tuned on the same cars. It
writes ``results/pp_tuning_grip.csv`` and picks the setting that finishes the most laps, then
the fastest of those.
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
from f1tenth_rl.tyre_models import GRIP_TRAIN, use_tyre_model

SCALES = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
FRICTION = [1.2, 1.35, 1.5, 1.65, 1.8]
GRIP_SCALES = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
GRIP_FRICTION = [0.7, 0.9, 1.1, 1.5]


def _job(a):
    scale, fl, track, trials, seed, tyre = a
    warnings.filterwarnings("ignore")
    use_tyre_model(tyre)
    s = summarise(evaluate(PurePursuit(PurePursuitConfig(speed_scale=scale, friction_limit=fl)), Track(track),
                           n_trials=trials, seed=seed))
    return {"speed_scale": scale, "friction_limit": fl, "track": track, "tyre": str(tyre),
            "lap_time_mean": s["lap_time_mean"], "completion_rate": s["completion_rate"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracks", nargs="+", default=["aut", "esp", "gbr", "mco"])
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--seed", type=int, default=777)  # same starts as the training-time evaluation
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=pathlib.Path, default=None)
    p.add_argument("--grip-limited", action="store_true", help="tune on saturating tyres (Stage 7)")
    args = p.parse_args()
    out = args.out or REPO_ROOT / "results" / ("pp_tuning_grip.csv" if args.grip_limited else "pp_tuning.csv")
    scales, friction, tyres = (GRIP_SCALES, GRIP_FRICTION, GRIP_TRAIN) if args.grip_limited else \
        (SCALES, FRICTION, [None])

    jobs = [(s, f, t, args.trials, args.seed, ty)
            for s, f in itertools.product(scales, friction) for t in args.tracks for ty in tyres]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(list(ex.map(_job, jobs, chunksize=4)))
    df["rel_pp"] = df["lap_time_mean"] / df["track"].map(PP_LAP)
    g = df.groupby(["speed_scale", "friction_limit"]).agg(
        completion=("completion_rate", "mean"), rel_pp=("rel_pp", "mean")).reset_index()
    df.to_csv(out, index=False)
    ok = g[g["completion"] == g["completion"].max()].sort_values("rel_pp")
    print(g.pivot(index="speed_scale", columns="friction_limit", values="rel_pp").round(4))
    best = ok.iloc[0]
    print(f"laps finished: {best.completion:.1%}")
    print(f"best safe setting: speed_scale={best.speed_scale} friction_limit={best.friction_limit} "
          f"-> {best.rel_pp:.4f} x Stage 1 Pure Pursuit time")
    print(df[(df.speed_scale == best.speed_scale) & (df.friction_limit == best.friction_limit)]
          .to_string(index=False))
    return best


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
