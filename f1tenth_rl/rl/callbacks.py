"""Training callback that measures lap time with the benchmark protocol.

Every ``eval_freq`` environment steps it runs ``n_trials`` deterministic random-start
laps on every evaluation track, logs lap time, completion and crash rate to
TensorBoard and to ``<run_dir>/eval_log.csv`` (the sample-efficiency curve), and keeps
the checkpoint with the best score as ``best_model.zip``.

Score = mean over tracks of (lap time if completed, else 2 x the Pure Pursuit time),
so a crash always ranks below a slow but finished lap.
"""

from __future__ import annotations

import csv
import itertools
import pathlib
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ..evaluation import evaluate
from ..sim import Conditions
from ..track import Track
from .features import FeatureConfig
from .policy_controller import PolicyController

# Stage 1 Pure Pursuit mean lap times (results/baselines_summary.csv), for the score
PP_LAP = {"aut": 17.12, "esp": 36.74, "gbr": 31.94, "mco": 28.86}


class LapEvalCallback(BaseCallback):
    def __init__(self, run_dir: pathlib.Path, feature_cfg: FeatureConfig, tracks: tuple,
                 eval_freq: int = 25_000, n_trials: int = 3, seed: int = 777, verbose: int = 1,
                 safety_filter: bool = False, eval_conditions: list | None = None):
        super().__init__(verbose)
        self.run_dir = pathlib.Path(run_dir)
        self.feature_cfg = feature_cfg
        self.tracks = {t: Track(t) for t in tracks}
        self.eval_freq = eval_freq
        self.n_trials = n_trials
        self.seed = seed
        self.safety_filter = safety_filter
        # (label, Conditions) pairs; the score averages over all of them
        self.eval_conditions = eval_conditions or [("nominal", Conditions())]
        self.best = np.inf
        self._next = eval_freq
        self._t0 = time.time()
        self._csv = self.run_dir / "eval_log.csv"

    def _init_callback(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self._csv, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "wall_s", "track", "lap_time_mean", "completion", "collision",
                                    "score", "condition"])

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next += self.eval_freq
            self.run_eval()
        return True

    def run_eval(self) -> float:
        policy = PolicyController(self.model, self.feature_cfg, name="eval")
        ctrl = policy
        if self.safety_filter:
            from ..safety import FilteredController

            ctrl = FilteredController(policy)
        rows, scores = [], []
        for (cond_label, cond), (name, track) in itertools.product(self.eval_conditions, self.tracks.items()):
            policy.conditions = cond  # privileged teachers see the true conditions
            res = evaluate(ctrl, track, n_trials=self.n_trials, seed=self.seed, conditions=cond)
            times = [r.lap_time for r in res if r.completed]
            comp = float(np.mean([r.completed for r in res]))
            coll = float(np.mean([r.collision for r in res]))
            lap = float(np.mean(times)) if times else float("nan")
            per_lap = [r.lap_time if r.completed else 2.0 * PP_LAP.get(name, 60.0) for r in res]
            score = float(np.mean(per_lap))
            scores.append(score / PP_LAP.get(name, 1.0))
            rows.append([self.num_timesteps, round(time.time() - self._t0, 1), name, lap, comp, coll, score,
                         cond_label])
            tag = "" if cond_label == "nominal" else f"_{cond_label}"
            self.logger.record(f"eval/{name}{tag}_lap_time", lap)
            self.logger.record(f"eval/{name}{tag}_completion", comp)
        rel = float(np.mean(scores))  # 1.0 = Pure Pursuit pace on average
        self.logger.record("eval/score_rel_pp", rel)
        with open(self._csv, "a", newline="") as f:
            csv.writer(f).writerows(rows)
        if rel < self.best:
            self.best = rel
            self.model.save(self.run_dir / "best_model.zip")
        if self.verbose:
            laps = " ".join(f"{r[2]}{'' if r[7] == 'nominal' else '/' + r[7]}={r[3]:.2f}({r[4]:.0%})" for r in rows)
            print(f"[eval] t={self.num_timesteps} score/PP={rel:.4f} best={self.best:.4f} {laps}", flush=True)
        return rel
