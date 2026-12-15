"""Evaluate the classical baselines on the benchmark maps.

    python scripts/evaluate_baselines.py                       # PP + MPC, all maps, 10 trials
    python scripts/evaluate_baselines.py --controllers pp --tracks aut --trials 3

Writes ``results/baselines_laps.csv`` (one row per trial), ``results/baselines_summary.csv``
and ``results/baselines.md`` (a table against the published benchmark numbers).
"""

import argparse
import pathlib
import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from f1tenth_rl.controllers import KinematicMPC, PurePursuit
from f1tenth_rl.evaluation import evaluate, summarise
from f1tenth_rl.track import REPO_ROOT, Track

CONTROLLERS = {"pp": PurePursuit, "mpc": KinematicMPC}

# Mean lap times (s) from Table II of Evans et al., "Unifying F1TENTH Autonomous Racing:
# Survey, Methods and Benchmarks", arXiv:2402.18558 (10 random-start laps, mu = 0.9 raceline).
PUBLISHED = {
    "Optimisation + tracking (PP)": {"aut": 16.79, "esp": 35.92, "gbr": 31.24, "mco": 28.08},
    "MPCC": {"aut": 16.87, "esp": 39.13, "gbr": 35.40, "mco": 31.53},
    "Follow-the-gap": {"aut": 19.10, "esp": 45.78, "gbr": 39.34, "mco": 34.99},
    "End-to-end DRL (TD3)": {"aut": 19.94, "esp": 46.37, "gbr": 40.22, "mco": 34.93},
}


def _job(args):
    ctrl_key, track_name, trials, seed = args
    warnings.filterwarnings("ignore")
    results = evaluate(CONTROLLERS[ctrl_key](), Track(track_name), n_trials=trials, seed=seed)
    return [r.row() for r in results], summarise(results)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--controllers", nargs="+", default=list(CONTROLLERS), choices=list(CONTROLLERS))
    p.add_argument("--tracks", nargs="+", default=["aut", "esp", "gbr", "mco"])
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = [(c, t, args.trials, args.seed) for c in args.controllers for t in args.tracks]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        outputs = list(ex.map(_job, jobs))

    laps = pd.DataFrame([row for rows, _ in outputs for row in rows])
    summary = pd.DataFrame([s for _, s in outputs])
    laps.to_csv(args.out / "baselines_laps.csv", index=False)
    summary.to_csv(args.out / "baselines_summary.csv", index=False)

    # markdown table: ours vs published
    lines = ["| Method | " + " | ".join(t.upper() for t in args.tracks) + " |",
             "|---|" + "---|" * len(args.tracks)]
    names = {"pure_pursuit": "Pure Pursuit on min-curvature raceline (ours)", "mpc": "Kinematic LTV-MPC on raceline (ours)"}
    for ctrl, grp in summary.groupby("controller", sort=False):
        cells = []
        for t in args.tracks:
            r = grp[grp.track == t].iloc[0]
            cell = f"{r.lap_time_mean:.2f} ± {r.lap_time_std:.2f}"
            if r.completion_rate < 1:
                cell += f" ({r.completion_rate:.0%} done)"
            cells.append(cell)
        lines.append(f"| {names.get(ctrl, ctrl)} | " + " | ".join(cells) + " |")
    for method, times in PUBLISHED.items():
        lines.append(f"| {method}, published | " + " | ".join(f"{times.get(t, float('nan')):.2f}" for t in args.tracks) + " |")
    table = "\n".join(lines)
    (args.out / "baselines.md").write_text(table + "\n")
    print(summary.to_string(index=False))
    print()
    print(table)


if __name__ == "__main__":
    main()
