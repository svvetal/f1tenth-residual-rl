"""Distil a privileged SAC teacher into a GRU student with DAgger (Stage 4).

    python scripts/distill_student.py runs/sac_residual_dr_priv_s0 --iters 12

Each DAgger iteration rolls out a mixture of student and teacher (teacher with
probability beta = 0.5^iter) in the domain-randomised env, labels every visited state
with the teacher's action (the teacher sees the true conditions), adds the episodes to
the dataset, and trains the student on random 64-step windows of the whole dataset.

Writes ``runs/<teacher>_student/``: ``config.json``, ``best_model.pt`` (best nominal
lap score), ``final_model.pt`` and ``distill_log.csv``.
"""

import argparse
import csv
import json
import pathlib
import time
import warnings

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv

from f1tenth_rl.evaluation import evaluate
from f1tenth_rl.rl import EnvConfig, FeatureBuilder, FeatureConfig, PolicyController, RacingEnv
from f1tenth_rl.rl.callbacks import PP_LAP
from f1tenth_rl.rl.student import GRUStudent
from f1tenth_rl.track import Track

PRIV = 4


def make_env(cfg, seed):
    def _f():
        warnings.filterwarnings("ignore")
        return RacingEnv(cfg, seed=seed)
    return _f


def collect(vec, teacher, student, beta, n_steps, rng):
    """Roll out the mixed policy; return a list of episodes (obs_student, teacher_action)."""
    n = vec.num_envs
    obs = vec.reset()
    h = None
    use_teacher = rng.random(n) < beta  # per-episode choice of who drives
    bufs = [([], []) for _ in range(n)]
    episodes = []
    for _ in range(n_steps // n):
        t_act, _ = teacher.predict(obs, deterministic=True)
        s_obs = obs[:, :-PRIV]
        with torch.no_grad():
            s_act, h = student(torch.as_tensor(s_obs, dtype=torch.float32)[:, None, :], h)
        s_act = s_act[:, 0].numpy()
        act = np.where(use_teacher[:, None], t_act, s_act)
        for i in range(n):
            bufs[i][0].append(s_obs[i])
            bufs[i][1].append(t_act[i])
        obs, _, dones, _ = vec.step(act)
        for i in np.flatnonzero(dones):
            episodes.append((np.array(bufs[i][0]), np.array(bufs[i][1])))
            bufs[i] = ([], [])
            h[:, i] = 0.0
            use_teacher[i] = rng.random() < beta
    for i in range(n):  # keep unfinished episodes too
        if len(bufs[i][0]) > 8:
            episodes.append((np.array(bufs[i][0]), np.array(bufs[i][1])))
    return episodes


def train(student, opt, data, epochs, window, batch, rng):
    lengths = np.array([len(o) for o, _ in data])
    weights = lengths / lengths.sum()
    n_batches = int(epochs * lengths.sum() / (window * batch))
    losses = []
    for _ in range(max(n_batches, 1)):
        idx = rng.choice(len(data), size=batch, p=weights)
        obs_b, act_b = [], []
        for i in idx:
            o, a = data[i]
            if len(o) <= window:
                start, w = 0, len(o)
            else:
                start, w = int(rng.integers(0, len(o) - window)), window
            pad = window - w
            obs_b.append(np.pad(o[start:start + w], ((0, pad), (0, 0)), mode="edge"))
            act_b.append(np.pad(a[start:start + w], ((0, pad), (0, 0)), mode="edge"))
        obs_t = torch.as_tensor(np.array(obs_b), dtype=torch.float32)
        act_t = torch.as_tensor(np.array(act_b), dtype=torch.float32)
        pred, _ = student(obs_t)
        burn = 8  # let the hidden state warm up before scoring
        loss = ((pred[:, burn:] - act_t[:, burn:]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def lap_score(student, fcfg, tracks):
    ctrl = PolicyController(student, fcfg, name="student")
    scores, laps = [], {}
    for name in tracks:
        res = evaluate(ctrl, Track(name), n_trials=2, seed=777)
        per = [r.lap_time if r.completed else 2.0 * PP_LAP[name] for r in res]
        scores.append(np.mean(per) / PP_LAP[name])
        laps[name] = float(np.mean(per))
    return float(np.mean(scores)), laps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("teacher", type=pathlib.Path)
    p.add_argument("--checkpoint", default="best_model.zip")
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--steps-per-iter", type=int, default=20_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--epochs", type=float, default=4.0)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    meta = json.loads((args.teacher / "config.json").read_text())
    tf = meta["features"]
    tf["preview_s"] = tuple(tf["preview_s"])
    teacher_fcfg = FeatureConfig(**tf)
    assert teacher_fcfg.privileged, "teacher must be trained with --privileged"
    student_fcfg = FeatureConfig(**{**tf, "privileged": False, "history": 1})
    tracks = tuple(json.loads(meta["args"]["tracks"].replace("'", '"')))
    cfg = EnvConfig(tracks=tracks, features=teacher_fcfg, randomize=meta["randomize"])

    out = args.teacher.parent / f"{args.teacher.name}_student"
    out.mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "algo": "student", "mode": meta["mode"], "name": out.name, "teacher": str(args.teacher),
        "features": {**meta["features"], "privileged": False, "history": 1}, "randomize": meta["randomize"],
        "args": {k: str(v) for k, v in vars(args).items()}}, indent=2))

    teacher = SAC.load(args.teacher / args.checkpoint, device="cpu")
    vec = SubprocVecEnv([make_env(cfg, 10_000 + args.seed * 100 + i) for i in range(args.n_envs)])
    student = GRUStudent(FeatureBuilder(teacher_fcfg).obs_dim - PRIV)
    opt = torch.optim.Adam(student.parameters(), lr=3e-4)
    data, best = [], np.inf
    log = open(out / "distill_log.csv", "w", newline="")  # noqa: SIM115 (kept open for the whole run)
    w = csv.writer(log)
    w.writerow(["iter", "beta", "dataset_steps", "loss", "score_rel_pp", *tracks, "wall_s"])
    t0 = time.time()
    for it in range(args.iters):
        beta = 0.5 ** it
        student.eval()
        data += collect(vec, teacher, student, beta, args.steps_per_iter, rng)
        student.train()
        loss = train(student, opt, data, args.epochs, args.window, args.batch, rng)
        student.eval()
        score, laps = lap_score(student, student_fcfg, tracks)
        steps = sum(len(o) for o, _ in data)
        w.writerow([it, beta, steps, loss, score, *[laps[t] for t in tracks], round(time.time() - t0)])
        log.flush()
        if score < best:
            best = score
            student.save(out / "best_model.pt")
        print(f"[dagger] iter {it} beta={beta:.3f} data={steps} loss={loss:.4f} score/PP={score:.4f} "
              + " ".join(f"{k}={v:.2f}" for k, v in laps.items()), flush=True)
    student.save(out / "final_model.pt")
    vec.close()
    print(f"[dagger] done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
