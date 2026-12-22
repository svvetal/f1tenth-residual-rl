"""Train a residual or end-to-end racing policy with Stable-Baselines3.

    python scripts/train.py --algo sac --mode residual --steps 500000           # SAC residual on Pure Pursuit
    python scripts/train.py --algo ppo --mode residual --steps 2000000 --n-envs 8
    python scripts/train.py --algo ppo --mode e2e --steps 5000000 --n-envs 8    # end-to-end reference
    python scripts/train.py --algo sac --mode residual --tracks aut --steps 50000 --eval-freq 10000  # smoke test

Writes ``runs/<name>/``: ``config.json``, ``eval_log.csv`` (lap time vs env steps),
TensorBoard logs, periodic checkpoints, ``best_model.zip`` and ``final_model.zip``.
"""

import argparse
import dataclasses
import json
import pathlib
import time
import warnings

# torch / SB3 stay imported at module level on purpose: SubprocVecEnv's forkserver preloads
# them once and every env worker shares those pages (~240 MB real memory per worker instead
# of ~490 MB when each worker imports torch itself).
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from f1tenth_rl.rl.callbacks import LapEvalCallback
from f1tenth_rl.rl.env import DR_RANGES, EnvConfig, RacingEnv
from f1tenth_rl.rl.features import FeatureConfig
from f1tenth_rl.sim import Conditions
from f1tenth_rl.track import REPO_ROOT
from f1tenth_rl.tyre_models import GRIP_EVAL, GRIP_TRAIN, TyreModel, use_tyre_model

# Checkpoint selection for randomised runs also looks at one mid-range perturbed setting, so
# "best" is not just the fastest policy at nominal conditions. Deliberately different from the
# Stage 4 test grid (scripts/evaluate_robustness.py).
EVAL_CONDITIONS = [("nominal", Conditions()),
                   ("perturbed", Conditions(mu_scale=0.75, delay_steps=1, scan_noise=0.02, odom_noise=0.1))]


def make_env_fn(cfg: EnvConfig, seed: int, tyre: TyreModel | None = None):
    def _f():
        warnings.filterwarnings("ignore")
        if tyre is not None:
            use_tyre_model(tyre)
        return RacingEnv(cfg, seed=seed)
    return _f


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["sac", "ppo", "rppo"], required=True, help="rppo = recurrent (LSTM) PPO")
    p.add_argument("--mode", choices=["residual", "e2e"], default="residual")
    p.add_argument("--tracks", nargs="+", default=["aut", "esp", "gbr", "mco"])
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=None, help="default: 4 for SAC, 8 for PPO")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-freq", type=int, default=25_000)
    p.add_argument("--eval-trials", type=int, default=3)
    p.add_argument("--device", default="auto")
    p.add_argument("--name", default=None)
    p.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "runs")
    p.add_argument("--base", choices=["pp", "pp_tuned"], default="pp",
                   help="residual base: Stage 1 Pure Pursuit or the tuned one (speed_scale 2.0)")
    p.add_argument("--safety-filter", action="store_true", help="Stage 3: train with the safety filter in the loop")
    p.add_argument("--randomize", action="store_true",
                   help="Stage 4: domain randomisation of friction, delay and sensor noise (env.DR_RANGES)")
    p.add_argument("--history", type=int, default=1, help="Stage 4: stack this many past observation frames")
    p.add_argument("--privileged", action="store_true", help="Stage 4 teacher: observe the true sim conditions")
    p.add_argument("--buffer-size", type=int, default=500_000, help="SAC replay buffer (~0.65 GB per 500k at 80-d obs)")
    p.add_argument("--torch-threads", type=int, default=2, help="CPU threads for the learner (keep low when "
                   "several runs share one machine)")
    p.add_argument("--speed-residual", choices=["add", "scale"], default="add",
                   help="residual speed: base + 2 m/s * a, or base * exp(0.45 a) (0.64x to 1.57x)")
    p.add_argument("--grip-limited", action="store_true",
                   help="Stage 7: train and select checkpoints on saturating Fiala tyres (GRIP_TRAIN, needs 4 envs)")
    p.add_argument("--max-steps", type=int, default=1000, help="control steps per episode")
    args = p.parse_args()

    n_envs = args.n_envs or (4 if args.algo == "sac" else 8)
    if args.grip_limited and n_envs != len(GRIP_TRAIN):
        p.error(f"--grip-limited runs one tyre per worker: use --n-envs {len(GRIP_TRAIN)}")
    if args.privileged and args.algo != "sac":
        p.error("--privileged teachers are SAC only (the student is distilled by scripts/distill_student.py)")
    base_tag = "_tunedbase" if (args.mode == "residual" and args.base == "pp_tuned") else ""
    sf_tag = "_filter" if args.safety_filter else ""
    dr_tag = ("_dr" if args.randomize else "") + (f"_h{args.history}" if args.history > 1 else "") + \
        ("_priv" if args.privileged else "") + ("_scale" if args.speed_residual == "scale" else "") + ("_grip" if args.grip_limited else "")
    name = args.name or f"{args.algo}_{args.mode}{base_tag}{sf_tag}{dr_tag}_s{args.seed}"
    run_dir = args.out / name
    run_dir.mkdir(parents=True, exist_ok=True)

    fcfg = FeatureConfig(mode=args.mode, base_speed_scale=2.0 if args.base == "pp_tuned" else 1.0,
                         history=args.history, privileged=args.privileged, speed_residual=args.speed_residual)
    cfg = EnvConfig(tracks=tuple(args.tracks), max_steps=args.max_steps, features=fcfg,
                    safety_filter=args.safety_filter, randomize=dict(DR_RANGES) if args.randomize else None)
    (run_dir / "config.json").write_text(json.dumps(
        {"algo": args.algo, "mode": args.mode, "name": name, "args": {k: str(v) for k, v in vars(args).items()},
         "features": dataclasses.asdict(fcfg), "safety_filter": args.safety_filter,
         "randomize": cfg.randomize, "tyres": [dataclasses.asdict(t) for t in GRIP_TRAIN] if args.grip_limited else None,
         "reward": dataclasses.asdict(cfg.reward)}, indent=2))

    tyres = GRIP_TRAIN if args.grip_limited else [None] * n_envs
    fns = [make_env_fn(cfg, args.seed * 1000 + i, tyres[i]) for i in range(n_envs)]
    if args.grip_limited:
        use_tyre_model(GRIP_EVAL)  # this process only runs the checkpoint evaluation
    vec = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    vec = VecMonitor(vec, str(run_dir / "monitor"), info_keywords=("track",))

    torch.set_num_threads(args.torch_threads)
    if args.algo == "sac":
        model = SAC(
            "MlpPolicy", vec, learning_rate=3e-4, buffer_size=args.buffer_size, batch_size=256, gamma=0.99, tau=0.005,
            learning_starts=10_000, train_freq=1, gradient_steps=1, ent_coef="auto",
            policy_kwargs={"net_arch": [256, 256]}, tensorboard_log=str(run_dir / "tb"), seed=args.seed,
            device=args.device, verbose=0,
        )
    elif args.algo == "rppo":
        from sb3_contrib import RecurrentPPO

        model = RecurrentPPO(
            "MlpLstmPolicy", vec, learning_rate=3e-4, n_steps=512, batch_size=1024, n_epochs=10, gamma=0.99,
            gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs={"net_arch": {"pi": [256], "vf": [256]}, "lstm_hidden_size": 128, "log_std_init": -1.0},
            tensorboard_log=str(run_dir / "tb"), seed=args.seed, device=args.device, verbose=0,
        )
    else:
        model = PPO(
            "MlpPolicy", vec, learning_rate=3e-4, n_steps=1024, batch_size=512, n_epochs=10, gamma=0.99,
            gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -1.0},
            tensorboard_log=str(run_dir / "tb"), seed=args.seed, device=args.device, verbose=0,
        )

    ckpt_every = max(args.steps // 10 // n_envs, 1)
    callbacks = CallbackList([
        LapEvalCallback(run_dir, fcfg, tuple(args.tracks), eval_freq=args.eval_freq, n_trials=args.eval_trials,
                        safety_filter=args.safety_filter, eval_conditions=EVAL_CONDITIONS if args.randomize else None),
        CheckpointCallback(ckpt_every, str(run_dir / "checkpoints"), name_prefix="model"),
    ])
    t0 = time.time()
    print(f"[train] {name}: {args.algo.upper()} {args.mode} on {args.tracks}, {args.steps} steps, {n_envs} envs, "
          f"device={model.device}", flush=True)
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="run", progress_bar=False)
    model.save(run_dir / "final_model.zip")
    callbacks.callbacks[0].run_eval()
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min -> {run_dir}", flush=True)
    vec.close()


if __name__ == "__main__":
    main()
