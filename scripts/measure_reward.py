"""Split the training reward into its terms on real 40 s episodes (one per track, same start).

    python scripts/measure_reward.py    # writes results/reward_terms.csv and results/reward_trace.csv

Runs the training environment itself, so the terms add up to exactly the reward the policy was
trained on (this is asserted at every step). "Pure Pursuit" is the same environment with a zero action.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from f1tenth_rl.rl.env import EnvConfig, RacingEnv
from f1tenth_rl.rl.features import V_NORM
from f1tenth_rl.track import REPO_ROOT

GAMMA = 0.99  # the discount used by every training run
TRACKS = ("aut", "esp", "gbr", "mco")
JOBS = [(c, t) for c in ("Pure Pursuit", "Residual SAC") for t in TRACKS]


def episode(job):
    warnings.filterwarnings("ignore")
    name, track = job
    env = RacingEnv(EnvConfig(tracks=(track,)), seed=0)
    model = None
    if name != "Pure Pursuit":
        from stable_baselines3 import SAC

        model = SAC.load(REPO_ROOT / "results" / "models" / "sac_residual_s1" / "best_model.zip", device="cpu")
    w = env.cfg.reward
    obs, _ = env.reset(options={"track": track, "s0": 0.0})
    rows, prev, done = [], np.zeros(2), False
    while not done:
        a = np.zeros(2) if model is None else np.clip(model.predict(obs, deterministic=True)[0].astype(float), -1, 1)
        d0 = env.sim.distance
        obs, r, crashed, truncated, _ = env.step(a)
        row = {"controller": name, "track": track, "t": len(rows) * env.sim.cfg.control_dt, "distance": env.sim.distance,
               "progress": (env.sim.distance - d0) / (V_NORM * env.sim.cfg.control_dt),
               "correction": -w.w_residual * float(a @ a), "jerk": -w.w_smooth * float((a - prev) @ (a - prev)),
               "crash": -w.crash_penalty * crashed, "reward": r}
        assert abs(row["progress"] + row["correction"] + row["jerk"] + row["crash"] - r) < 1e-9
        rows.append(row)
        prev, done = a, crashed or truncated
    env.close()
    df = pd.DataFrame(rows)
    value = np.zeros(len(df))  # discounted sum of the rewards that actually followed each step
    for i in range(len(df) - 1, -1, -1):
        value[i] = df.reward[i] + GAMMA * (value[i + 1] if i + 1 < len(df) else 0.0)
    return df.assign(value=value)


def main():
    with ProcessPoolExecutor(4) as ex:
        dfs = list(ex.map(episode, JOBS))
    rows = []
    for (name, track), d in zip(JOBS, dfs):
        full = d.value[: max(len(d) - 460, 1)]  # 460 steps on, the remaining weight is below 1%
        rows.append({"controller": name, "track": track, "steps": len(d), "crashed": bool(d.crash.min() < 0),
                     "distance_m": d.distance.iloc[-1], "progress": d.progress.sum(), "correction": d.correction.sum(),
                     "jerk": d.jerk.sum(), "crash": d.crash.sum(), "total": d.reward.sum(), "mean_value": full.mean()})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(REPO_ROOT / "results" / "reward_terms.csv", index=False)
    pd.concat([d for (_, t), d in zip(JOBS, dfs) if t == "mco"]).round(5).to_csv(
        REPO_ROOT / "results" / "reward_trace.csv", index=False)
    print(out.to_string())
    print(out.groupby("controller")[["progress", "correction", "jerk", "total", "mean_value"]].mean().round(2))


if __name__ == "__main__":
    main()
