# F1TENTH Residual RL

Safe, adaptive residual reinforcement learning for 1:10-scale autonomous racing, in simulation.
The project learns SAC and PPO policies that add small corrections on top of a classical
raceline tracker, then tests how well they hold up under conditions they never trained on.

**Status:** Stage 1 is done. The simulator, racelines and classical baselines are built and
benchmarked. Stages 2 to 6 are on the [roadmap](#roadmap).

![Racelines](results/racelines.png)

## Stage 1 results: classical baselines

Each controller ran 10 laps per map. Every lap started at standstill from a random point on
the centerline, and the lap time includes that standing start. The protocol matches the
[Unifying F1TENTH benchmark](https://arxiv.org/abs/2402.18558) (Evans et al., 2024), so the
published numbers can be compared directly.

Mean ± std lap time, in seconds:

| Method | AUT | ESP | GBR | MCO |
|---|---|---|---|---|
| Pure Pursuit on min-curvature raceline (ours) | 17.12 ± 0.09 | 36.74 ± 0.12 | 31.94 ± 0.12 | 28.86 ± 0.09 |
| Kinematic LTV-MPC on min-curvature raceline (ours) | **17.03 ± 0.13** | **36.51 ± 0.14** | **31.52 ± 0.15** | **28.53 ± 0.11** |
| Optimisation + tracking (Pure Pursuit), published | 16.79 | 35.92 | 31.24 | 28.08 |
| MPCC, published | 16.87 | 39.13 | 35.40 | 31.53 |
| Follow-the-gap, published | 19.10 | 45.78 | 39.34 | 34.99 |
| End-to-end DRL (TD3), published | 19.94 | 46.37 | 40.22 | 34.93 |

* All 80 laps finished with no collisions.
* Our Pure Pursuit is 2.0 to 2.8% slower than the published Pure Pursuit, and our MPC is
  0.9 to 1.6% slower. Both are faster than the published MPCC and end-to-end DRL numbers.
* The MPC tracks the raceline more tightly than Pure Pursuit: 0.055 to 0.075 m mean lateral
  error against 0.096 to 0.109 m. It costs about 27 ms per step against 0.06 ms
  (cvxpy + OSQP, one CPU core), which still fits the 40 ms budget at 25 Hz.
* Raw per-lap data: [`results/baselines_laps.csv`](results/baselines_laps.csv).
  Summary: [`results/baselines_summary.csv`](results/baselines_summary.csv).

![One lap on AUT](results/lap_aut.png)

**Why we are a little slower than the published numbers.** The remaining 1 to 3% gap is
consistent across maps, which points to setup differences rather than a bug. The published
run used a different simulator build (Euler integration, its own map smoothing and width
clipping), while ours uses f1tenth_gym v1.0 with RK4 and the raw benchmark centerlines. The
planned flying-lap times of our racelines (16.07 s, 35.31 s, 30.37 s and 27.44 s) are below
the published measured times, so the racelines themselves are not the bottleneck.

## How it works

```
maps/<track>/            occupancy grid + centerline (+ generated raceline)
        │
        ▼
f1tenth_rl/raceline.py   min-curvature QP  →  friction-limited speed profile
        │
        ▼
f1tenth_rl/controllers/  Pure Pursuit | LTV-MPC    (later: + residual SAC/PPO, safety filter)
        │  (steer, target speed) @ 25 Hz
        ▼
f1tenth_rl/sim.py        f1tenth_gym single-track model @ 100 Hz, lap timing, collisions
        │
        ▼
f1tenth_rl/evaluation.py random-start laps → metrics → results/
```

**Raceline** ([`raceline.py`](f1tenth_rl/raceline.py)). This is the minimum-curvature method
of Heilmeier et al. (2019), using TUM's `trajectory_planning_helpers`. A QP picks a lateral
offset for every centerline point that minimises total squared curvature, while keeping a
0.55 m margin to each wall. A forward and backward pass then builds the fastest speed
profile within a friction-scaled g-g limit (mu = 0.9, 8.5 m/s² lateral and longitudinal, top
speed 8 m/s). These are the benchmark's settings.

**Pure Pursuit** ([`pure_pursuit.py`](f1tenth_rl/controllers/pure_pursuit.py)). The lookahead
distance is 0.8 m + 0.6 m × v/8. The controller steers along the arc through the lookahead
point and commands the raceline speed, capped by the lateral-friction limit at the current
steering angle.

**Kinematic LTV-MPC** ([`mpc.py`](f1tenth_rl/controllers/mpc.py)). The model is a kinematic
bicycle, re-linearised every step around the time-parametrised raceline, with 10 knots at
0.1 s and steering, steering-rate, acceleration and speed limits. It is built once as a
parametrised cvxpy problem and solved with OSQP warm starts. Two details mattered:

1. *Reference spacing.* Reference knots are spaced by the speed the car can actually reach,
   not the planned speed. Without this, a standing start asks the car to reach points metres
   away, the solver cuts the corner, and the car hit a wall in 1 of 3 GBR trials.
2. *Speed-loop lag.* The gym tracks speed commands with a proportional loop whose time
   constant is about 0.2 s. Commanding the planned speed two knots (0.2 s) ahead cut MPC lap
   times by 2 to 3%. The same speed preview made Pure Pursuit slightly slower, so only the
   MPC uses it. Unmodelled lag like this is the kind of mismatch the Stage 2 residual policy
   is meant to learn.

**Simulator wrapper** ([`sim.py`](f1tenth_rl/sim.py)). This wraps f1tenth_gym v1.0
(gymnasium API, single-track dynamic model, 100 Hz physics) and adds a 25 Hz control rate,
random starts, wrap-safe progress tracking along the centerline, and a footprint-vs-map
collision check on top of the gym's LiDAR time-to-collision check. Every later stage uses
this wrapper, so RL results stay comparable with the table above.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # installs f1tenth_gym v1.0 from GitHub
# TUM's helpers pin quadprog==0.1.7, which has no wheel for new Pythons; install without deps
pip install --no-deps trajectory-planning-helpers==0.79

python scripts/generate_racelines.py      # writes maps/<track>/<track>_raceline.csv
python scripts/evaluate_baselines.py      # 10 random-start laps × 2 controllers × 4 maps (~5 min on 4 cores)
python scripts/plot_baselines.py          # results/racelines.png, results/lap_aut.png
pytest                                     # 13 tests, ~15 s
```

Tested with Python 3.13, NumPy 2.x, gymnasium 0.29.1 and cvxpy 1.9 on Linux.

## Repository layout

```
f1tenth_rl/
  track.py          Track, Path2D, Raceline: geometry, projection, gym Track adapter
  raceline.py       min-curvature raceline + speed profile
  sim.py            RaceSim: single-agent wrapper, lap timing, collisions
  evaluation.py     benchmark protocol, LapResult, summaries
  controllers/      Controller interface, PurePursuit, KinematicMPC
scripts/            generate_racelines.py, evaluate_baselines.py, plot_baselines.py
maps/               AUT, ESP, GBR, MCO from the Unifying F1TENTH benchmark
results/            CSVs, tables and figures produced by the scripts
tests/              geometry, raceline, controller and simulator tests
```

## Roadmap

| Stage | Weeks | Goal |
|---|---|---|
| 1. Simulator and classical baselines | 1–2 | **Done.** Racelines, Pure Pursuit, MPC, benchmark-matched evaluation |
| 2. Residual RL | 3–5 | SAC and PPO residuals on Pure Pursuit (Stable-Baselines3), LiDAR + odometry observations, plus an end-to-end PPO reference |
| 3. Safety filter | 5–6 | Predictive or control-barrier filter on the combined action; crashes with and without it |
| 4. Adaptation | 6–8 | Randomise friction, delay and sensor noise; compare memoryless, GRU and teacher-student policies |
| 5. Stress tests | 8–9 | Unseen tracks, out-of-range conditions, higher-fidelity tyre model |
| 6. Write-up | 10 | Results tables, GIFs, short arXiv-style report |

## References

* B. D. Evans, R. Trumpp, M. Caccamo, F. Jahncke, J. Betz, H. W. Jordaan, H. A. Engelbrecht.
  *Unifying F1TENTH Autonomous Racing: Survey, Methods and Benchmarks.* arXiv:2402.18558, 2024.
  [Code](https://github.com/BDEvan5/f1tenth_benchmarks).
* A. Heilmeier et al. *Minimum curvature trajectory planning and control for an autonomous
  race car.* Vehicle System Dynamics, 2019.
  [trajectory_planning_helpers](https://github.com/TUMFTM/trajectory_planning_helpers).
* [f1tenth_gym](https://github.com/f1tenth/f1tenth_gym) v1.0.0.

## Licence

The code is MIT. The maps in `maps/` come from
[BDEvan5/f1tenth_benchmarks](https://github.com/BDEvan5/f1tenth_benchmarks) under Apache-2.0;
see [`maps/NOTICE`](maps/NOTICE).
