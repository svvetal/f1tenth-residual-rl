"""Compare lap times in f1tenth_gym_ros with this repo's Python sim from the same starts.

    python ros/compare_python.py results/ros/laps.csv > results/ros/ros_vs_python.md

For every lap in the ROS log (written by ros/rl_drive_node.py), the same controller runs one
lap in ``RaceSim`` from the same arclength start. Prints a markdown table per track and controller.
"""

import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.evaluation import run_lap
from f1tenth_rl.sim import RaceSim
from f1tenth_rl.track import Track

REFS = {"pure_pursuit": {}, "pure_pursuit_tuned": {"speed_scale": 2.0, "friction_limit": 1.5}}


def controller(name: str):
    base = name.removesuffix("+filter")
    if base in REFS:
        ctrl = PurePursuit(PurePursuitConfig(**REFS[base]))
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(REPO / "results" / "models" / base)
    if name.endswith("+filter"):
        from f1tenth_rl.safety import FilteredController

        ctrl = FilteredController(ctrl)
    return ctrl


def main():
    warnings.filterwarnings("ignore")
    ros = pd.read_csv(sys.argv[1])
    ros = ros[ros.lap == 1]
    rows = []
    for (track_name, name), g in ros.groupby(["track", "controller"], sort=False):
        track, ctrl = Track(track_name), controller(name)
        for _, r in g.iterrows():
            sim = RaceSim(track, seed=0)
            py = run_lap(sim, ctrl, float(r.start_s)).row()
            sim.close()
            rows.append({"track": track_name, "controller": name, "start_s": r.start_s, "ros": r.lap_time,
                             "ros_ok": bool(r.completed), "py": py["lap_time"], "py_ok": bool(py["completed"])})
    df = pd.DataFrame(rows)
    df["diff"] = df.ros - df.py
    print("Lap times (s) in f1tenth_gym_ros (ROS 2) vs this repo's Python sim, same controller and start.\n")
    print("| Track | Controller | laps | ROS mean | Python mean | mean diff | max abs diff | finished ROS / Python |")
    print("|---|---|---|---|---|---|---|---|")
    for (t, c), g in df.groupby(["track", "controller"], sort=False):
        both = g[g.ros_ok & g.py_ok]
        print(f"| {t} | {c} | {len(g)} | {g.ros[g.ros_ok].mean():.2f} | {g.py[g.py_ok].mean():.2f} | "
              f"{both['diff'].mean():+.2f} | {np.abs(both['diff']).max():.2f} | {g.ros_ok.sum()} / {g.py_ok.sum()} |")


if __name__ == "__main__":
    main()
