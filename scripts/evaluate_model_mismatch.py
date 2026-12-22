"""Stage 5: tyre-model mismatch. Do the policies survive tyres that run out of grip?

    python scripts/evaluate_model_mismatch.py results/models/sac_residual_s0 results/models/sac_residual_tunedbase_filter_s1+filter ...

Every controller was trained and tuned on f1tenth_gym's single-track model, whose linear tyres
never saturate. Here each one runs ``--trials`` random standing-start laps per map on the
same car with Fiala brush tyres (``f1tenth_rl.tyre_models``): identical at small slip, but
capped at a grip ceiling of ``D * mu * F_z``. The racelines need about 1.3 g, so ``D = 1.25``
is below what the nominal raceline asks for. A run path ending in ``+filter`` is wrapped in
the safety filter, whose internal model still assumes linear tyres; ``+gripfilter`` gives the
filter one fixed saturating tyre (``GRIP_EVAL``, not the true one) to plan with.

Writes ``results/<prefix>_laps.csv``, ``results/<prefix>.md`` (one row per controller) and
``results/<prefix>_by_method.md`` (seeds pooled: laps finished mean (min-max) over seeds).
"""

import argparse
import pathlib
import re
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.sim import Conditions, RaceSim
from f1tenth_rl.track import REPO_ROOT, Track
from f1tenth_rl.tyre_models import GRIP_EVAL, TyreModel, use_tyre_model

TRACKS = ["aut", "esp", "gbr", "mco"]
# (label, tyre model or None for the gym's linear tyres)
TYRES = [
    ("linear (training model)", None),
    ("Fiala, ceiling 2.0", TyreModel(D=2.0)),
    ("Fiala, ceiling 1.5", TyreModel(D=1.5)),
    ("Fiala, ceiling 1.25", TyreModel(D=1.25)),
    ("Fiala 1.5 + sliding 0.8 + friction circle", TyreModel(D=1.5, slide=0.8, friction_circle=True)),
]
REFS = {"pure_pursuit": {}, "pure_pursuit_tuned": {"speed_scale": 2.0, "friction_limit": 1.5},
        # scripts/tune_pure_pursuit.py --grip-limited
        "pure_pursuit_grip": {"speed_scale": 0.9, "friction_limit": 1.1}}


def _controller(ref: str):
    base, _, filt = ref.partition("+")
    if base in REFS:
        ctrl = PurePursuit(PurePursuitConfig(**REFS[base]))
        ctrl.name = base
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(base)
        ctrl.conditions = Conditions()  # privileged teachers see nominal conditions; tyres are unknown to all
    name = ctrl.name
    if filt:
        from f1tenth_rl.safety import FilteredController, SafetyFilterConfig

        ctrl = FilteredController(ctrl, SafetyFilterConfig(tyre=GRIP_EVAL if filt == "gripfilter" else None))
        name += f"+{filt}"
    return ctrl, name


def _job(a):
    ref, ti, trials, seed = a
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    label, tm = TYRES[ti]
    use_tyre_model(tm)
    ctrl, name = _controller(ref)
    rows = []
    for track_name in TRACKS:
        track = Track(track_name)
        sim = RaceSim(track, seed=seed)
        starts = np.random.default_rng(seed).uniform(0.0, track.length, size=trials)
        for i, s0 in enumerate(starts):
            r = run_lap(sim, ctrl, float(s0), trial=i).row()
            r.update(method=name, tyres=label)
            rows.append(r)
        sim.close()
    return rows


def _table(laps: pd.DataFrame, key: str, n_laps: int, pooled: bool) -> str:
    labels = [t[0] for t in TYRES]
    head = ("Cell = laps finished" + (" per seed, mean (min-max) over seeds" if pooled else f" of {n_laps}")
            + " / mean lap time of finished laps relative to Stage 1 Pure Pursuit on the gym's tyres "
            "(lower is faster).")
    lines = [head, "", f"| {'Method' if pooled else 'Controller'} |" + (" seeds | " if pooled else " ")
             + " | ".join(labels) + " |", "|---|" + ("---|" if pooled else "") + "---|" * len(labels)]
    for m, g in laps.groupby(key, sort=False):
        cells = []
        for lbl in labels:
            gc = g[g.tyres == lbl]
            rel = gc.rel[gc.completed].mean()
            rel_s = "" if np.isnan(rel) else f" · {rel:.3f}"
            if pooled:
                fin = gc.groupby("method").completed.sum()
                cells.append(f"{fin.mean():.1f} ({fin.min()}-{fin.max()})" if len(fin) > 1 else f"{int(fin.iloc[0])}")
                cells[-1] += rel_s
            else:
                cells.append(f"{int(gc.completed.sum())}/{len(gc)}{rel_s}")
        seeds = f" {g.method.nunique()} |" if pooled else ""
        lines.append(f"| {m} |{seeds} " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders; append +filter to wrap one in the safety filter")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--prefix", default="stage5_mb")
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results")
    p.add_argument("--append", action="store_true", help="add the runs to an existing <prefix>_laps.csv")
    args = p.parse_args()

    refs = list(args.runs) if args.append else ["pure_pursuit", "pure_pursuit_tuned", "pure_pursuit_tuned+filter",
                                                *args.runs]
    jobs = [(r, ti, args.trials, args.seed) for r in dict.fromkeys(refs) for ti in range(len(TYRES))]
    with ProcessPoolExecutor(args.workers) as ex:
        laps = pd.DataFrame([row for rows in ex.map(_job, jobs) for row in rows])
    if args.append:
        old = pd.read_csv(args.out / f"{args.prefix}_laps.csv")
        laps = pd.concat([old, laps[~laps.method.isin(old.method)]] if len(laps) else [old], ignore_index=True)
    laps.to_csv(args.out / f"{args.prefix}_laps.csv", index=False)

    pp_nom = laps[(laps.method == "pure_pursuit") & (laps.tyres == TYRES[0][0])].groupby("track").lap_time.mean()
    laps["rel"] = laps.lap_time / laps.track.map(pp_nom)
    laps["family"] = laps.method.map(lambda m: re.sub(r"_s\d+", "", m))
    n = args.trials * len(TRACKS)
    per_run = _table(laps, "method", n, pooled=False)
    by_method = _table(laps, "family", n, pooled=True)
    (args.out / f"{args.prefix}.md").write_text(per_run + "\n")
    (args.out / f"{args.prefix}_by_method.md").write_text(by_method + "\n")
    print(by_method)


if __name__ == "__main__":
    main()
