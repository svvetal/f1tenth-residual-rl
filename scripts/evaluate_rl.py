"""Evaluate trained policies with the Stage 1 benchmark protocol and build the Stage 2 table.

    python scripts/evaluate_rl.py runs/sac_residual_s0 runs/ppo_residual_s0 runs/ppo_e2e_s0
    python scripts/evaluate_rl.py runs/*_s* --trials 10 --checkpoint best_model.zip

Every policy and the two Pure Pursuit references (Stage 1 and tuned) run the same
10 random standing-start laps per map (seed 12345, as in Stage 1). Runs whose names
differ only in ``_s<seed>`` are pooled into mean +- std across seeds.

Writes ``results/stage2_laps.csv``, ``results/stage2_summary.csv``, ``results/stage2.md``
and ``results/stage2_learning_curves.png`` (lap time vs env steps from ``eval_log.csv``).
"""

import argparse
import pathlib
import re
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import evaluate
from f1tenth_rl.track import REPO_ROOT, Track

TRACKS = ["aut", "esp", "gbr", "mco"]
TUNED_PP = {"speed_scale": 2.0, "friction_limit": 1.5}  # from scripts/tune_pure_pursuit.py


def _job(a):
    kind, ref, track, trials, seed, ckpt = a
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    if kind == "pp":
        ctrl = PurePursuit(PurePursuitConfig(**ref[1]))
        ctrl.name = ref[0]
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(ref, checkpoint=ckpt)
    return [r.row() for r in evaluate(ctrl, Track(track), n_trials=trials, seed=seed)]


def method_of(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


PP_LAP = {"aut": 17.12, "esp": 36.74, "gbr": 31.94, "mco": 28.86}


def learning_curves(run_dirs, out, smooth: int = 3):
    """Two panels vs env steps: laps finished, and lap time of finished laps (both rolling means)."""
    groups: dict[str, list[pd.DataFrame]] = {}
    for d in run_dirs:
        f = pathlib.Path(d) / "eval_log.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        if "condition" in df:
            df = df[df["condition"] == "nominal"]
        df["rel"] = df["lap_time_mean"] / df["track"].map(PP_LAP)
        g = df.groupby("timesteps").agg(completion=("completion", "mean"), rel=("rel", "mean"))
        groups.setdefault(method_of(pathlib.Path(d).name), []).append(g)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    for k, (m, curves) in enumerate(sorted(groups.items())):
        color = f"C{k}"
        for key, ax in (("completion", ax0), ("rel", ax1)):
            c = pd.concat([g[key] for g in curves], axis=1).sort_index()
            c = c.rolling(smooth, min_periods=1).mean()
            mu = c.mean(axis=1)
            label = f"{m} ({c.shape[1]} seed{'s' if c.shape[1] > 1 else ''})"
            ax.plot(mu.index / 1e6, (100 * mu if key == "completion" else mu).values, color=color, label=label)
            if c.shape[1] > 1:
                lo, hi = c.min(axis=1), c.max(axis=1)
                if key == "completion":
                    lo, hi = 100 * lo, 100 * hi
                ax.fill_between(mu.index / 1e6, lo, hi, color=color, alpha=0.15)
    ax0.set_ylabel("laps finished [%]")
    ax0.set_ylim(0, 105)
    ax1.axhline(1.0, color="k", ls="--", lw=1, label="Pure Pursuit (Stage 1)")
    ax1.axhline(0.8744, color="grey", ls=":", lw=1.2, label="Pure Pursuit (tuned)")
    ax1.set_ylabel("lap time / Stage 1 Pure Pursuit\n(finished laps only)")
    ax1.set_ylim(0.75, 1.15)
    ax1.set_xscale("log")
    ax1.set_xlabel("environment steps (millions, log scale)")
    for ax in (ax0, ax1):
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=7, ncol=2)
    fig.suptitle(f"Training-time evaluation (3 laps per track every 25k steps, rolling mean of {smooth})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=pathlib.Path)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--checkpoint", default="best_model.zip")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results")
    p.add_argument("--prefix", default="stage2")
    p.add_argument("--curves-only", action="store_true", help="only redraw the learning curves")
    args = p.parse_args()

    runs = [r for r in args.runs if (r / args.checkpoint).exists()]
    if args.curves_only:
        learning_curves(runs, args.out / f"{args.prefix}_learning_curves.png")
        return
    refs = [("pp", ("pure_pursuit", {}), t) for t in TRACKS] + \
           [("pp", ("pure_pursuit_tuned", TUNED_PP), t) for t in TRACKS]
    jobs = [(k, ref, t, args.trials, args.seed, args.checkpoint) for k, ref, t in refs]
    jobs += [("rl", str(r), t, args.trials, args.seed, args.checkpoint) for r in runs for t in TRACKS]
    with ProcessPoolExecutor(args.workers) as ex:
        laps = pd.DataFrame([row for rows in ex.map(_job, jobs) for row in rows])

    laps["method"] = laps["controller"].map(method_of)
    laps.to_csv(args.out / f"{args.prefix}_laps.csv", index=False)
    per_run = laps.groupby(["method", "controller", "track"]).agg(
        lap=("lap_time", "mean"), completion=("completed", "mean"), collision=("collision", "mean"),
        lat=("mean_abs_lat_error", "mean")).reset_index()
    summary = per_run.groupby(["method", "track"]).agg(
        lap_mean=("lap", "mean"), lap_std=("lap", "std"), seeds=("controller", "nunique"),
        completion=("completion", "mean"), collision=("collision", "mean")).reset_index()
    summary.to_csv(args.out / f"{args.prefix}_summary.csv", index=False)

    order = ["pure_pursuit", "pure_pursuit_tuned"] + sorted(m for m in summary.method.unique()
                                                            if not m.startswith("pure_pursuit"))
    lines = ["| Method | seeds | " + " | ".join(t.upper() for t in TRACKS) + " | crashes |",
             "|---|---|" + "---|" * len(TRACKS) + "---|"]
    for m in order:
        s = summary[summary.method == m].set_index("track")
        cells = []
        for t in TRACKS:
            r = s.loc[t]
            if np.isnan(r.lap_mean):
                cells.append("DNF")
            else:
                std = f" ± {r.lap_std:.2f}" if r.seeds > 1 else ""
                cells.append(f"{r.lap_mean:.2f}{std}" + ("" if r.completion == 1 else f" ({r.completion:.0%} fin.)"))
        crashes = laps[laps.method == m]["collision"].sum()
        n = len(laps[laps.method == m])
        lines.append(f"| {m} | {int(s.seeds.max())} | " + " | ".join(cells) + f" | {crashes}/{n} |")
    table = "\n".join(lines)
    (args.out / f"{args.prefix}.md").write_text(table + "\n")
    print(table)
    learning_curves(runs, args.out / f"{args.prefix}_learning_curves.png")


if __name__ == "__main__":
    main()
