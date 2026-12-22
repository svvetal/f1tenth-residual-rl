"""Collect the numbers behind the project page's charts into docs/data.js, straight from results/.

    python scripts/make_site_data.py

Nothing on the page is typed in by hand: change a CSV, re-run this, and the charts follow.
"""

import json

import pandas as pd

from f1tenth_rl.track import REPO_ROOT

R = REPO_ROOT / "results"
TRACKS = ["aut", "esp", "gbr", "mco"]


def relative(laps, pp):
    """Mean over tracks of (mean finished lap / Pure Pursuit lap), seeds averaged first."""
    done = laps[laps.completed]
    per = done.groupby(["track", "controller"]).lap_time.mean().groupby("track").mean()
    return float((per / pp).mean())


def pace():
    laps = pd.read_csv(R / "stage2_laps.csv")
    pp = laps[laps.method == "pure_pursuit"].groupby("track").lap_time.mean()
    base = pd.read_csv(R / "baselines_laps.csv")
    seeds3 = pd.read_csv(R / "stage3_seeds_laps.csv")
    best = seeds3[seeds3.controller.str.startswith("sac_residual_tunedbase_s") & (seeds3["filter"])]
    rows = [("Pure Pursuit", laps[laps.method == "pure_pursuit"]),
            ("LTV-MPC", base[base.controller.str.contains("mpc")]),
            ("End-to-end PPO", laps[laps.method == "ppo_e2e"]),
            ("Tuned Pure Pursuit", laps[laps.method == "pure_pursuit_tuned"]),
            ("Residual PPO", laps[laps.method == "ppo_residual"]),
            ("Residual SAC", laps[laps.method == "sac_residual"]),
            ("Residual SAC, tuned base + filter", best)]
    return [{"name": n, "rel": round(relative(g, pp), 4), "crashes": int(g.collision.sum()), "laps": len(g),
             "seeds": int(g.controller.nunique()),
             "tracks": {t: round(float(g[g.completed & (g.track == t)].lap_time.mean()), 2) for t in TRACKS}}
            for n, g in rows]


def curves():
    pp = {"aut": 17.12, "esp": 36.74, "gbr": 31.94, "mco": 28.86}
    out = {}
    for name, pattern in (("Residual SAC", "sac_residual_s*"), ("Residual PPO", "ppo_residual_s*"),
                          ("End-to-end PPO", "ppo_e2e_s*")):
        runs = []
        for d in sorted((R / "models").glob(pattern)):
            df = pd.read_csv(d / "eval_log.csv")
            # training score: a crashed lap counts as twice the Pure Pursuit time, so it is always defined
            df["rel"] = df.score / df.track.map(pp)
            runs.append(df.groupby("timesteps").rel.mean().reset_index(drop=True))
            steps = sorted(df.timesteps.unique())
        m = pd.concat(runs, axis=1).dropna().rolling(3, min_periods=1).mean()
        out[name] = [[int(s), round(float(v), 4)] for s, v in zip(steps, m.mean(axis=1))]
    return out


def filter_crashes():
    laps = pd.concat([pd.read_csv(R / "stage3_laps.csv"), pd.read_csv(R / "stage3_seeds_laps.csv")])
    laps = laps.drop_duplicates(["track", "controller", "trial", "filter"])
    names = [("Reckless Pure Pursuit", "pure_pursuit_reckless"), ("End-to-end PPO", "ppo_e2e"),
             ("Residual PPO", "ppo_residual"), ("Residual SAC", "sac_residual"),
             ("Residual SAC, tuned base", "sac_residual_tunedbase"),
             ("Trained with the filter on", "sac_residual_tunedbase_filter")]
    fam = laps.controller.str.replace("+filter", "", regex=False).str.replace(r"_s\d+$", "", regex=True)
    rows = []
    for label, key in names:
        g = laps[fam == key]
        off, on = g[~g["filter"]], g[g["filter"]]
        rows.append({"name": label, "off": round(float(100 * off.collision.mean()), 1), "on": round(float(100 * on.collision.mean()), 1),
                     "off_n": f"{int(off.collision.sum())}/{len(off)}", "on_n": f"{int(on.collision.sum())}/{len(on)}"})
    return rows


def grid(path, key, columns, names):
    laps = pd.read_csv(path)
    rows = []
    for label, methods in names:
        g = laps[laps.method.isin(methods)]
        if not len(g):
            print("no laps for", label)
            continue
        rows.append({"name": label, "seeds": len(methods),
                     "cells": [round(100 * float(g[g[key] == c].completed.mean()), 1) for c, _ in columns]})
    return {"columns": [c for _, c in columns], "rows": rows}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k of n laps, in percent."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, 100 * (mid - half)), 100 * (mid + half)


H4 = [f"sac_residual_dr_h4_scale_s{i}" for i in range(3)]
STUDENT = "sac_residual_dr_priv_scale_s0_student"


def unseen():
    laps = pd.read_csv(R / "stage5_unseen_laps.csv")
    laps = laps[laps.condition == "nominal"]
    pp = laps[(laps.method == "pure_pursuit") & laps.completed].groupby("track").lap_time.mean()
    rows = [("Pure Pursuit", ["pure_pursuit"]), ("Tuned Pure Pursuit", ["pure_pursuit_tuned"]),
            ("End-to-end PPO", ["ppo_e2e_s0"]), ("Residual SAC", ["sac_residual_s0", "sac_residual_s1"]),
            ("+ randomised, 4 frames", H4), ("GRU student", [STUDENT])]
    out = []
    for name, methods in rows:
        row = {"name": name}
        for key, suffix in (("off", ""), ("on", "+filter")):
            g = laps[laps.method.isin([m + suffix for m in methods])]
            row[key] = {"rel": round(relative(g, pp), 4), "done": int(g.completed.sum()), "laps": len(g)}
        out.append(row)
    return out


def faults():
    laps = pd.read_csv(R / "stage5_stress_laps.csv")
    cond = [("steer offset 3°", "Steering bent 3°"), ("motor gain 1.1", "Motor 10% too fast"),
            ("payload +30% + mu 0.8 + 1°", "Payload, 80% grip, 1°")]
    rows = [("Tuned Pure Pursuit", ["pure_pursuit_tuned"]), ("Residual SAC", ["sac_residual_s1"]),
            ("Residual SAC, tuned base", ["sac_residual_tunedbase_s1"]), ("+ randomised, 4 frames", H4),
            ("GRU student", [STUDENT])]
    return {"columns": [c for _, c in cond], "rows": [
        {"name": n, "cells": [[round(100 * float(laps[laps.method.isin([m + f for m in ms]) & (laps.condition == c)]
                                                 .completed.mean()), 1) for f in ("", "+filter")] for c, _ in cond]}
        for n, ms in rows]}


def cornering():
    """Share of a lap spent above each lateral acceleration, on the gym's own tyres (one lap per track)."""
    df = pd.read_csv(R / "lateral_accel.csv")
    df = df[df.tyres == "gym"]
    bins = [c for c in df if c.startswith("h") and c[1:].replace(".", "").isdigit()]
    out = {}
    for name in ("Pure Pursuit", "Tuned Pure Pursuit", "Residual SAC", "SAC, grip-limited"):
        h = df[df.controller == name][bins].sum()
        out[name] = [round(100 * float(x), 1) for x in h[::-1].cumsum()[::-1] / h.sum()][:36]
    return out


def reward():
    """Reward terms along one lap of Monaco: [distance, progress, cost], averaged over 0.2 s."""
    df = pd.read_csv(R / "reward_trace.csv")
    out = {}
    for name, g in df.groupby("controller"):
        g = g[g.distance <= 179.1]
        cost = (g.correction + g.jerk).rolling(5, center=True, min_periods=1).mean()
        prog = g.progress.rolling(5, center=True, min_periods=1).mean()
        out[name] = [[round(float(v), 3) for v in row] for row in zip(g.distance, prog, cost)][::2]
    return out


def main():
    data = {"pace": pace(), "curves": curves(), "filter": filter_crashes()}
    laps = pd.read_csv(R / "stage4_laps.csv")
    print("stage 4 conditions:", list(laps.condition.unique()))
    print("stage 4 methods:", list(laps.method.unique()))
    data["robust"] = grid(R / "stage4_laps.csv", "condition",
                          [("nominal", "Nominal"), ("mu 0.8", "80% grip"), ("mu 0.65", "65% grip"),
                           ("delay 80 ms", "+80 ms delay"), ("mu 0.7 + 80 ms + noise", "Low grip, delay, noise")],
                          [("Pure Pursuit", ["pure_pursuit"]), ("Tuned Pure Pursuit", ["pure_pursuit_tuned"]),
                           ("Residual SAC", ["sac_residual_s1"]),
                           ("+ randomised training", ["sac_residual_dr_scale_s0", "sac_residual_dr_scale_s1"]),
                           ("+ 4-frame history", [f"sac_residual_dr_h4_scale_s{i}" for i in range(3)]),
                           ("GRU student", ["sac_residual_dr_priv_scale_s0_student"])])
    grip = R / "stage7_grip_laps.csv"
    if grip.exists():
        data["grip"] = grid(grip, "tyres",
                            [("linear (training model)", "Unlimited grip"), ("Fiala, ceiling 2.0", "2.1 g limit"),
                             ("Fiala, ceiling 1.5", "1.6 g limit"), ("Fiala, ceiling 1.25", "1.3 g limit"),
                             ("Fiala 1.5 + sliding 0.8 + friction circle", "1.6 g, slides")], GRIP_ROWS)
    data["gripCI"] = [[[round(x, 1) for x in wilson(round(c / 100 * n), n)] for c in r["cells"]]
                      for r in data["grip"]["rows"] for n in [40 * r["seeds"]]]
    data["unseen"] = unseen()
    data["faults"] = faults()
    data["cornering"] = cornering()
    data["reward"] = reward()
    out = REPO_ROOT / "docs" / "data.js"
    out.write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("wrote", out)
    for r in data["pace"]:
        print(r)
    for r in data["filter"]:
        print(r)
    for r in data["robust"]["rows"]:
        print(r)


GRIP_ROWS = [("Pure Pursuit", ["pure_pursuit"]), ("Pure Pursuit, tuned for speed", ["pure_pursuit_tuned"]),
             ("Pure Pursuit, retuned for grip", ["pure_pursuit_grip"]),
             ("Residual SAC", ["sac_residual_s0", "sac_residual_s1"]),
             ("SAC trained with a grip limit", ["sac_residual_scale_grip_s0", "sac_residual_scale_grip_s1"])]

if __name__ == "__main__":
    main()
