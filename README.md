# F1TENTH Residual RL

Safe, adaptive residual reinforcement learning for 1:10-scale autonomous racing, in simulation.
The project learns SAC and PPO policies that add small corrections on top of a classical
raceline tracker, then tests how well they hold up under conditions they never trained on.

**Status:** Stages 1 to 5 are done: classical baselines, residual SAC/PPO, a predictive
safety filter, domain randomisation, and stress tests on unseen tracks and actuator faults.
**Read the [tyre-model limitation](#important-limitation-the-simulators-tyres-never-run-out-of-grip)
before quoting any speed-up**: the simulator's tyres never saturate, and the learned policies
exploit that. Stage 6 is the [report](paper/report.pdf). The policies also run in the official F1TENTH [ROS 2 simulator](#ros-2-deployment-the-policies-run-unchanged-in-f1tenth_gym_ros).

**Report:** [paper/report.pdf](paper/report.pdf) (4 pages, all stages and the tyre limitation).

![Ghost race on GBR](results/figures/race_gbr.gif)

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

## Stages 2 to 4 results

All numbers use the Stage 1 protocol: 10 random standing-start laps per map with seed 12345,
and the best checkpoint of each run. Lap times are relative to Stage 1 Pure Pursuit,
averaged over AUT, ESP, GBR and MCO, finished laps only (lower is faster). Models are in
[`results/models/`](results/models).

**Stage 2: residual RL** ([`results/stage2.md`](results/stage2.md))

| Method | seeds | lap time vs Stage 1 PP | crashes |
|---|---|---|---|
| Pure Pursuit (Stage 1) | 1 | 1.000 | 0/40 |
| Pure Pursuit, tuned speed knobs | 1 | 0.874 | 0/40 |
| End-to-end PPO (LiDAR + odometry, 5M steps) | 1 | 0.918 | 4/40 |
| PPO residual on Pure Pursuit (2M steps) | 2 | 0.862 | 2/80 |
| SAC residual on Pure Pursuit (0.5M steps) | 2 | **0.837** | 2/80 |
| SAC residual on tuned Pure Pursuit | 1 | **0.795** | 4/40 |

SAC passes the tuned Pure Pursuit after about 75k environment steps, and PPO after about
300k. Without the filter, longer training trades reliability for speed: the final
checkpoints of two runs stopped finishing ESP and GBR.

![Learning curves](results/stage2_learning_curves.png)

**Stage 3: safety filter** ([`results/stage3.md`](results/stage3.md), second seed in
[`results/stage3_seeds.md`](results/stage3_seeds.md)). With the filter, all
9 controllers finished all 360 laps. The cost is 0.1 to 4% of lap time; the reckless Pure
Pursuit, which crashes every lap on its own, gets 0.869 with the filter. The safest fast
controller is SAC residual on the tuned base plus the filter: 0.827 and 0.831 on two seeds,
with 0 crashes, 5% faster than tuned Pure Pursuit. Without the filter the same policies crash
4 and 9 times in 40 laps. A policy trained with the filter in the loop is just as
fast with the filter, but crashes 30/40 laps without it: it learns to lean on the filter.
The filter's rollout matches the simulator to within micrometres
(`tests/test_safety.py`). Getting there needed the gym's 20 ms steering delay on every
predicted step, and its speed and steering loops held across the RK4 stages.

![Safety filter on AUT](results/figures/filter_aut.gif)

**Stage 4: robustness** ([`results/stage4.md`](results/stage4.md), seeds pooled in
[`results/stage4_by_method.md`](results/stage4_by_method.md)). The table shows laps finished out of 20 (5 per map) with the filter off,
averaged over seeds. "Scaling" runs let the residual scale the base speed by 0.64× to 1.57×,
in place of the ±2 m/s additive residual.

| Controller | seeds | nominal | 80% grip | 65% grip | +80 ms delay | 70% grip + 80 ms + noise | nominal lap time |
|---|---|---|---|---|---|---|---|
| Pure Pursuit (Stage 1) | 1 | 20 | 20 | 0 | 2 | 0 | 1.000 |
| Pure Pursuit, tuned | 1 | 20 | 1 | 0 | 0 | 0 | 0.874 |
| SAC, nominal training | 1 | 20 | 15 | 0 | 0 | 0 | 0.835 |
| SAC + DR, scaling | 2 | 20 | 18 | 9.5 | 13 | 8 | 0.864 |
| SAC + DR + 4-frame history, scaling | 3 | 19.7 | 14.7 | 8.3 | **19.7** | 6.7 | 0.842 |
| Privileged SAC teacher, scaling | 1 | 20 | 14 | 10 | 14 | 8 | 0.819 |
| GRU student distilled with DAgger | 1 | 20 | **20** | 10 | 14 | 8 | **0.819** |
| Recurrent PPO + DR (±2 m/s) | 1 | 19 | 5 | 0 | 1 | 1 | 0.881 |
| Recurrent PPO + DR, scaling (stopped at 1.8 of 2 M steps) | 1 | 20 | 17 | 0 | 17 | **12** | 0.928 |

* **Memory handles actuation delay.** With 80 ms extra delay, the 4-frame history finishes
  98% of laps on every seed. Memoryless randomised SAC finishes 65%, and Pure Pursuit 10%.
* **The distilled GRU student matches its privileged teacher** (0.819) without seeing the
  true conditions, and is steadier than the teacher at 80% grip.
* **The combined perturbation and very low grip are not solved.** Every scaling policy
  finishes 7 to 8 of 20 laps in the combined case. An earlier ±2 m/s history policy
  finished 14, but three new seeds finished 3, 8 and 9, so that result was seed luck.
  Letting the residual scale speed raised 65%-grip completion from 5–9 to 8–10 laps.
* **Recurrent PPO trades speed for steadiness.** With the scaling residual it finishes 12 of 20
  laps in the combined case, the most of any method (one seed), but laps at 0.928, slower than
  every SAC variant. Its run ended at 1.8 of 2 M steps, and
  the saved best checkpoint is from 1.6 M steps (`results/models/rppo_residual_dr_scale_s0/NOTE.md`).

![80 ms delay on GBR](results/figures/delay_gbr.gif)

![Robustness race on GBR](results/figures/robust_gbr.gif)

## Stage 5 results: stress tests and a simulator limitation

### Important limitation: the simulator's tyres never run out of grip

The f1tenth_gym single-track model uses linear tyres: lateral force keeps growing with slip
angle, so there is no grip ceiling. A real tyre with the simulator's friction (μ ≈ 1.05) holds
about 1 g in a corner. Lateral acceleration on one lap each of AUT and GBR:

| Controller | 95th percentile | Peak | Typical front slip |
|---|---|---|---|
| Stage 1 Pure Pursuit | 1.1–1.3 g | ~2 g | 0.2 rad |
| Tuned Pure Pursuit | 2.3–2.8 g | 4.5–5.4 g | 0.33 rad |
| SAC residual + safety filter | 2.7–3.1 g | 4–6.6 g | 0.5 rad |
| SAC + DR + 4-frame history | 2.0–2.4 g | ~4 g | 0.33 rad |

So **part of the 13–20% speed-up over Stage 1 Pure Pursuit comes from using grip a real car
does not have**, and the tuned Pure Pursuit bar (0.874) exploits the same flaw. To measure it,
a follow-up test uses a saturating
Fiala brush tyre that matches the simulator at small slip but caps grip. Laps finished of 20 (seeds pooled):

| Controller | gym tyres | ceiling 2.0 g | 1.5 g | 1.25 g | 1.5 g + sliding friction + friction circle |
|---|---|---|---|---|---|
| Pure Pursuit (Stage 1) | 20 | 20 | 14 | 8 | 14 |
| Pure Pursuit (tuned) | 20 | 0 | 0 | 0 | 0 |
| End-to-end PPO | 17 | 8 | 1 | 0 | 0 |
| Every residual policy (SAC, PPO, DR, history, teacher, student, recurrent PPO) | 17–20 | 0–1 | 0 | 0 | 0 |

The safety filter does not help, because its internal model has the same unlimited tyres.
Friction randomisation does not help either, because scaling μ does not add a ceiling.

The results in this README are kept as they are and should be read as results *for this
simulator*. The fix, which is left as future work, is to train and filter with a saturating
tyre model (or a randomised grip ceiling) and to retune Pure Pursuit to respect it.

### Unseen tracks

Budapest, Hockenheim, Monza and Oschersleben from
[f1tenth_racetracks](https://github.com/f1tenth/f1tenth_racetracks) (fetched by
`scripts/fetch_unseen_tracks.py`; GPL-3, so not bundled). No controller was trained or tuned on
them. They are 3–4× longer than the training maps. 5 random-start laps per track, full table in
`results/stage5_unseen.md`. Lap time is relative to Stage 1 Pure Pursuit on the same track.

| Controller | nominal, no filter | nominal, filter | 80% grip + 40 ms, no filter | 80% grip + 40 ms, filter |
|---|---|---|---|---|
| Pure Pursuit (Stage 1) | 13/20 · 1.000 | 20/20 · 1.002 | 8/20 · 1.016 | 10/20 · 1.022 |
| Pure Pursuit (tuned) | 10/20 · 0.944 | 19/20 · 0.948 | 5/20 · 0.987 | 5/20 · 0.990 |
| SAC residual (2 seeds) | 36/40 · 0.919 | 40/40 · 0.928 | 29/40 · 0.937 | 19/40 · 0.957 |
| SAC on tuned base | 15/20 · 0.903 | 20/20 · 0.925 | 11/20 · 0.928 | 4/20 · 0.963 |
| End-to-end PPO | 19/20 · 0.969 | 20/20 · 0.985 | 2/20 · 1.108 | 0/20 |
| SAC + DR + 4-frame history (3 seeds) | 52/60 · 0.955 | 56/60 · 0.963 | 51/60 · 0.955 | 50/60 · 0.974 |
| Privileged teacher | 20/20 · 0.906 | 20/20 · 0.918 | 20/20 · 0.937 | 19/20 · 0.953 |
| GRU student | 20/20 · 0.902 | 20/20 · 0.918 | 20/20 · 0.918 | 11/20 · 0.945 |

* **Residual policies transfer to new tracks**, keeping a 5–10% lap-time gain, which is smaller
  than on the training maps. The end-to-end policy transfers worst.
* **The filter fixes nominal crashes on new tracks** (it brought Pure Pursuit from 13 to 20 of 20),
  but **with a model mismatch it can make things worse**: at 80% grip it lowered completion for
  several policies (the student fell from 20 to 11), because it plans with nominal grip and
  steers into a backup manoeuvre that the slippery car cannot follow.
* **The GRU student and teacher are the most robust**, finishing every lap under reduced grip and
  delay on tracks they never saw.

### Actuator and sensor faults

Perturbations never seen in training, on the four training maps, 5 random-start laps each
(full table: `results/stage5_stress.md`). Laps finished of 20 · relative lap time:

| Controller | nominal | steer offset 3° | motor 10% fast | payload + 80% grip + 1° offset |
|---|---|---|---|---|
| Pure Pursuit (tuned) | 20 · 0.874 | 14 · 0.905 | 0 | 0 |
| Pure Pursuit (tuned) + filter | 20 · 0.887 | 16 · 0.925 | 20 · 0.846 | 15 · 0.915 |
| SAC residual | 20 · 0.835 | 20 · 0.846 | 14 · 0.765 | 13 · 0.842 |
| SAC residual + filter | 20 · 0.842 | 20 · 0.855 | 20 · 0.799 | 20 · 0.861 |
| SAC on tuned base | 18 · 0.796 | 8 · 0.818 | 0 | 0 |
| SAC on tuned base + filter | 20 · 0.828 | 19 · 0.847 | 20 · 0.799 | 18 · 0.851 |
| SAC + DR + history (3 seeds, mean) | 19.7 · 0.842 | 13.7 · 0.850 | 14.3 · 0.764 | 18.3 · 0.853 |
| SAC + DR + history + filter (3 seeds) | 20 · 0.848 | 18.7 · 0.863 | 20 · 0.798 | 20 · 0.864 |
| GRU student | 20 · 0.819 | 16 · 0.827 | 15 · 0.756 | 16 · 0.835 |
| GRU student + filter | 20 · 0.833 | 20 · 0.842 | 20 · 0.798 | 20 · 0.852 |

* **The safety filter is what makes faults survivable.** A motor that runs 10% faster than
  commanded crashes every lap of the tuned Pure Pursuit and of SAC on the tuned base; with the
  filter every controller finishes 19–20 of 20. Under these faults the filter's model still
  has the right grip, which is the case it was built for, unlike the low-grip tests above.
* **A weak motor (85%) and 1° steering offset are harmless** for every controller; they only
  cost lap time.
* **Two perturbations have no effect, for known reasons.** 30% LiDAR dropout (beams return max
  range) is removed by the min-pooling of the 1080 beams into 54. A 30% payload scales mass
  and yaw inertia together, which leaves the single-track model's equations unchanged.

## ROS 2 deployment: the policies run unchanged in f1tenth_gym_ros

![Pure Pursuit vs SAC residual in the F1TENTH ROS 2 simulator](results/ros/gbr_pp_vs_sac.gif)

The trained controllers also drive the official F1TENTH ROS 2 simulator
([f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros), `dev-humble`, RViz), through
`ros/rl_drive_node.py`: it subscribes to `/scan` and `/ego_racecar/odom`, runs the policy at
25 Hz and publishes `/drive` (`AckermannDriveStamped`). The bridge runs its own physics in
wall-clock time, and the node rebuilds the policy's state from what ROS publishes (it has no
direct access to slip or the actual steering angle). Every ROS lap finished, and lap times
agree with this repo's Python simulator from the same starts:

| Track | Controller | laps | ROS | Python | difference |
|---|---|---|---|---|---|
| GBR | Pure Pursuit | 4 | 31.90 s | 31.96 s | −0.06 s |
| GBR | Tuned Pure Pursuit | 1 | 28.16 s | 28.28 s | −0.12 s |
| GBR | SAC residual | 5 | 27.16 s | 27.15 s | +0.01 s |
| GBR | SAC on tuned base + safety filter | 1 | 27.52 s | 26.80 s | +0.72 s |
| GBR | GRU student | 1 | 26.72 s | 26.68 s | +0.04 s |
| AUT / ESP / MCO | SAC residual | 4 each | 13.69 / 31.76 / 24.00 s | 13.65 / 31.73 / 23.95 s | +0.03 to +0.05 s |
| AUT / ESP / MCO | Pure Pursuit | 3 each | 17.12 / 36.83 / 28.83 s | 17.13 / 36.85 / 28.88 s | −0.01 to −0.05 s |

The filtered run is the exception: the filter's ~8 ms per step runs inside the real-time loop,
so its commands arrive later than in the lock-stepped Python simulator. RViz videos of every run
are in [`results/ros/videos/`](results/ros/videos) (top-down laps on all four tracks, a chase
camera on GBR and the side-by-side above); `ros/record.sh` reproduces them on a hidden Xvfb
display. The tyre limitation above applies here too, because the ROS bridge uses the same
single-track gym model.

## Stages 2 to 4: learning on top of the tracker

**Residual RL** ([`f1tenth_rl/rl/`](f1tenth_rl/rl)). The policy outputs a bounded correction
of up to ±0.10 rad steering and ±2 m/s speed. That correction is added to the Pure Pursuit
command, and the result is clipped to the car's limits and to the same 8 m/s top speed as the
raceline. The observation has these parts:

* 54 LiDAR beams (min-pooled from 1080, 10 m range)
* speed, yaw rate, slip and steering angle
* lateral and heading error to the raceline
* raceline curvature and speed at 8 points up to 10 m ahead
* the base command and the previous command

The end-to-end PPO reference sees only the LiDAR, odometry and previous-command parts. The
reward is centerline progress per step, minus small penalties for residual size, action
jerk and safety-filter interventions, and −10 for a crash. Episodes last 40 s from a random
standing start on a random track, so the policy learns standing starts and flying laps.
Training uses Stable-Baselines3. `scripts/train.py` logs lap time against environment
steps on all four maps with the benchmark protocol.

**A stronger baseline** ([`scripts/tune_pure_pursuit.py`](scripts/tune_pure_pursuit.py)).
The benchmark's speed profile is conservative (mu = 0.9) compared with the simulated tyres.
Any policy allowed to go faster beats it, so "beats Pure Pursuit" alone would overstate
what RL adds. A grid search over Pure Pursuit's two speed knobs, under the same 8 m/s cap,
finds a setting 12.6% faster than Stage 1 with no crashes. RL results are reported against
both.

**Predictive safety filter** ([`f1tenth_rl/safety.py`](f1tenth_rl/safety.py)). At every step
the filter predicts 1.5 s ahead: it applies the proposed command, then hands over to a
slowed Stage 1 Pure Pursuit. The rollout uses the simulator's own single-track model (RK4,
speed and steering loops, steering delay), and every footprint pose is checked against the
map's distance field. If the predicted path comes within 8 cm of a wall, the backup command
is used instead. This costs about 3 ms per step. Two modelling details turned out to matter.
First, the gym reports v·cos(β) as speed, not v. Second, the backup's raceline projection
must be warm-started, because otherwise it can snap to a nearby parallel straight on
Monaco. The filter can run at evaluation only, or inside training (`--safety-filter`).

**Adaptation** (Stage 4). At every reset, `--randomize` samples these conditions:

* tyre friction from 0.6 to 1.1 × nominal
* 0 to 2 control steps of extra actuation delay
* LiDAR noise from 0 to 5 cm
* odometry noise from 0 to 0.2

Four policies are compared:

1. a memoryless SAC
2. SAC with a 4-frame history stack
3. recurrent PPO with an LSTM
4. a teacher-student pair, where a privileged SAC teacher that sees the true conditions is
   distilled into a GRU student with DAgger ([`scripts/distill_student.py`](scripts/distill_student.py))

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # installs f1tenth_gym v1.0 from GitHub
# TUM's helpers pin quadprog==0.1.7, which has no wheel for new Pythons; install without deps
pip install --no-deps trajectory-planning-helpers==0.79

python scripts/generate_racelines.py      # writes maps/<track>/<track>_raceline.csv
python scripts/evaluate_baselines.py      # 10 random-start laps × 2 controllers × 4 maps (~5 min on 4 cores)
python scripts/plot_baselines.py          # results/racelines.png, results/lap_aut.png

pip install -e ".[rl]"                    # Stage 2+: stable-baselines3, sb3-contrib, torch
python scripts/train.py --algo sac --mode residual --steps 500000      # settings of every run: results/models/*/config.json
python scripts/evaluate_rl.py results/models/sac_residual_s*           # Stage 2 table + learning curves
python scripts/evaluate_safety.py results/models/sac_residual_s1       # Stage 3: with / without the filter
python scripts/evaluate_robustness.py results/models/sac_residual_dr_* # Stage 4: friction, delay, noise
python scripts/fetch_unseen_tracks.py                                  # Stage 5: held-out tracks
python scripts/evaluate_robustness.py RUNS --conditions unseen --filter --prefix stage5_unseen
python scripts/evaluate_robustness.py RUNS --conditions stress --filter --prefix stage5_stress
python scripts/visualize_laps.py --track gbr pp pp_tuned results/models/sac_residual_s1   # figure + GIF
pytest                                     # 27 tests, ~30 s

# ROS 2 Humble + a built f1tenth_gym_ros (dev-humble) workspace in ~/f1tenth_ros_ws, Xvfb, ffmpeg
ros/record.sh gbr results/models/sac_residual_s1 overview 1 gbr_sac -p start_s:=0.0   # video + lap time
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
| 2. Residual RL | 3–5 | **Done.** SAC and PPO residuals on Pure Pursuit (Stable-Baselines3), LiDAR + odometry observations, plus an end-to-end PPO reference |
| 3. Safety filter | 5–6 | **Done.** Predictive or control-barrier filter on the combined action; crashes with and without it |
| 4. Adaptation | 6–8 | **Done.** Randomise friction, delay and sensor noise; compare memoryless, GRU and teacher-student policies |
| 5. Stress tests | 8–9 | **Done.** Unseen tracks, actuator and sensor faults, saturating tyre model (exposed the tyre limitation) |
| 6. Write-up | 10 | **Done.** [paper/report.pdf](paper/report.pdf), source in `paper/` |
| ROS 2 deployment | extra | **Done.** Policies run in f1tenth_gym_ros; RViz videos; lap times match the Python sim |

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
