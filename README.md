# Residual RL for F1TENTH racing

A Soft Actor-Critic policy that corrects a classical racing controller, a predictive safety filter that keeps it off the walls, and a test of what happens when the simulator's tyres become realistic.

**[Project page with videos](https://svvetal.github.io/f1tenth-residual-rl/)** · **[Report (PDF)](paper/corl/report.pdf)** · **[Every experiment in detail](docs/EXPERIMENTS.md)**

![Three controllers on tyres with a grip limit: the policy trained on unlimited grip crashes, the grip-limited policy finishes ahead of retuned Pure Pursuit](docs/img/grip.gif)

*Same start, tyres limited to about 1.6 g. Amber was trained on the standard simulator and crashes. Red was trained with a grip limit and finishes 2.1 s ahead of Pure Pursuit retuned for these tyres. Shown at 2x speed.*

## Results at a glance

| | Laps finished | Lap time |
|---|---|---|
| **Standard simulator** | | |
| Pure Pursuit, tuned | 40 of 40 | 12.6% less |
| Residual SAC | 78 of 80 | **16.2% less** |
| Residual SAC on the tuned controller, with safety filter | 80 of 80 | **17.1% less** |
| **Tyres with a grip limit** | | |
| Pure Pursuit, retuned | 160 of 160 | 10.7% more |
| Residual SAC from the standard simulator | 0 of 320 | |
| Residual SAC trained with a grip limit | 306 of 320 | **4.1% more** |

All results are in simulation. Lap times are averages over four tracks, relative to standard Pure Pursuit.

## Why add RL to a classical controller?

Pure Pursuit [[3]](#ref-3) follows a racing line planned offline [[2]](#ref-2). It is reliable, but it knows nothing about tyre slip, actuator lag or how much room is left on the track. End-to-end RL can learn those things, and has beaten expert players in racing games [[4]](#ref-4), [[5]](#ref-5), but it has to learn to drive from nothing. Residual RL keeps the controller and learns only the correction [[6]](#ref-6), [[7]](#ref-7). It has already been used for F1TENTH [[1]](#ref-1) racing, in simulation [[8]](#ref-8) and on a real car [[9]](#ref-9). This project asks how much it adds over a well-tuned controller, and how much of that is real.

| Classical problem | What I used | Measured result |
|---|---|---|
| Speed is set by a cautious plan | Residual SAC on top of Pure Pursuit | 16.2% less lap time than standard Pure Pursuit, 4.2% less than a tuned one |
| Pushing harder causes crashes | A filter that simulates 1.5 s ahead | 0 crashes in 440 laps by 11 controllers |
| Commands arrive late | Randomised training and a 4-frame history | 98% of laps finished with 80 ms extra delay; Pure Pursuit finishes 10% |
| Tyres run out of grip | Retraining on tyres with a grip limit | 96% of laps finished, 6.0% less lap time than Pure Pursuit retuned for those tyres |

## How it works

Pure Pursuit proposes a steering angle and speed 25 times a second. The policy adds a small correction. A policy that outputs zero is exactly Pure Pursuit, so training starts from a car that already drives.

![Control loop: raceline, Pure Pursuit plus SAC correction, safety filter, car](docs/img/control-loop.svg)

| Part | Details |
|---|---|
| Policy sees | 80 numbers: 54 LiDAR sectors, speed, yaw rate, slip, steering, last command, tracking error, raceline curvature and speed up to 10 m ahead, and the Pure Pursuit command |
| Policy does | Adds up to ±0.10 rad of steering and ±2 m/s of speed. Later versions scale the speed by 0.64 to 1.57 instead |
| Reward | Metres gained along the track, minus small costs for large or jerky corrections, minus 10 for a crash. [Explained below](#the-reward) |
| Algorithm | SAC [[10]](#ref-10), two 256-unit layers, 500,000 driving steps on four tracks. Compared with residual and end-to-end PPO [[11]](#ref-11), all from Stable-Baselines3 [[12]](#ref-12) |
| Simulator | F1TENTH gym with the CommonRoad single-track car model [[19]](#ref-19) and four tracks from a published benchmark [[20]](#ref-20) |

### The reward

$$r_t = \frac{\Delta s_t}{v_{\max}\,\Delta t} - 0.05\,\lVert a_t\rVert^2 - 0.05\,\lVert a_t - a_{t-1}\rVert^2 - 10\cdot\mathbf{1}[\text{crash}]$$

| Term | What it means | Points in a 40 s episode, Pure Pursuit | Residual SAC |
|---|---|---:|---:|
| Progress | Metres gained along the track, scaled so that 8 m/s earns 1 per step | 776.9 | 925.9 |
| Correction size | Stay with Pure Pursuit unless a change pays for itself | 0 | −57.9 |
| Change since the last step | Move the correction smoothly | 0 | −4.8 |
| Crash | 10 points, and the episode ends | 0 | 0 |

With a discount of 0.99, a steady reward is worth 100 times one step. For the trained policy that is about 86 points, so a crash really costs about 96: the 10-point fine plus the driving that no longer happens. Runs trained with the safety filter also pay 0.3 for each step it takes over. No term mentions tyre grip, which is how the policy could exploit the simulator without the reward showing it.

The [project page](https://svvetal.github.io/f1tenth-residual-rl/#reward) derives each term. The numbers come from [`scripts/measure_reward.py`](scripts/measure_reward.py), averaged over the four training tracks.

![Reward per step along one lap: the policy earns more than Pure Pursuit in the corners and pays a small steady cost](docs/img/chart-reward.png)

**Training**

![Training loop: drive, score, store, learn, with timed laps every 25,000 steps](docs/img/training-loop.svg)

**Safety filter**

![Safety filter: simulate 1.5 s ahead, send the command if clear of walls, otherwise send the backup](docs/img/safety-filter.svg)

This is the backup-controller form of a predictive safety filter [[13]](#ref-13), [[14]](#ref-14).

## Results

### Faster than a tuned classical controller

![Lap time of each controller relative to Pure Pursuit, by track](docs/img/chart-pace.png)

Beating the standard controller proves little, because its speed profile is cautious. I grid-searched its speed settings first and compared against the fastest crash-free version. Residual SAC is 16.2% quicker than standard Pure Pursuit and 4.2% quicker than the tuned one (two training seeds, 78 of 80 laps finished).

### The safety filter removed every crash

![Crash rate with and without the filter](docs/img/chart-filter.png)

With the filter on, 11 controllers drove 440 laps on the training tracks without a crash, for 0.1 to 4% more lap time. Policies trained with the filter always on learned to lean on it, and crashed in 70% of laps without it.

### Memory handles delay

![Laps finished under changed conditions](docs/img/chart-robust.png)

Training draws new friction, delay and sensor noise for every episode [[15]](#ref-15), [[16]](#ref-16). A policy that also sees its last four observations finished 98% of laps with 80 ms of extra actuation delay, on three training seeds. Pure Pursuit finished 10%. Low grip and delay together remain unsolved. A student network trained by a teacher that knows the true conditions [[17]](#ref-17), [[18]](#ref-18) was the best all-rounder on tracks it had never seen.

### New tracks and faults

![Lap time and laps finished on four unseen tracks](docs/img/chart-unseen.png)

On four longer tracks that were never used in training, residual SAC keeps an 8% advantage over Pure Pursuit. The filter also handles a motor that runs 10% too fast, which crashes tuned Pure Pursuit on every lap. It is only as good as its model, though: with less grip than it assumes, it can make things worse.

### Finding and fixing a simulator exploit

The simulator's tyres never run out of grip: the harder the car corners, the more they push back. The car's friction would allow about 1 g of cornering. Residual SAC spends 29% of a lap above that and peaks at 2.3 to 2.6 g, a known kind of simulator exploit [[21]](#ref-21) and a form of reward hacking [[22]](#ref-22).

![Share of a lap spent above each lateral acceleration](docs/img/chart-cornering.png)

I replaced the tyres with a standard model that saturates, a Fiala brush tyre [[23]](#ref-23), [[24]](#ref-24), and drove the same policies again. Every lap ended in a crash.

So I trained the residual policy again, on four versions of the car with different grip limits, and retuned Pure Pursuit on the same four. I then tested both on tyres neither had seen. Pure Pursuit became reliable by slowing down. The new policy finished 306 of 320 laps and was 6.0% faster than the retuned controller, on both training seeds.

![Laps finished as the tyres become realistic](docs/img/chart-grip.png)

### ROS 2

![Pure Pursuit and residual SAC in the F1TENTH ROS 2 simulator](results/ros/gbr_pp_vs_sac.gif)

The same policies run as a ROS 2 [[25]](#ref-25) Humble node in the official F1TENTH simulator, from `/scan` and `/ego_racecar/odom` to `/drive`. For residual SAC, average lap times on the four tracks were within 0.05 s of my training simulator ([table](results/ros/ros_vs_python.md), [videos](results/ros/videos)).

## What I learned

- **Tune the baseline before claiming a win.** Most of my first speed-up disappeared once Pure Pursuit was tuned properly: 16.2% became 4.2%. The smaller number is the one that says what learning added.
- **A policy will use whatever the simulator gives it.** My fastest policies cornered at about 2 g, twice what this car's friction allows. I found it by checking a physical quantity, not by looking at reward.
- **Fix the simulator, not the symptom.** Randomising friction did not help, because the tyres still had no limit. A better safety filter did not rescue the old policies either. Training on tyres that saturate did.
- **A safety net changes what is learned.** Policies trained with the filter on relied on it. Training without it and adding it afterwards gave policies that were fast and could mostly drive alone.
- **The last checkpoint is rarely the best one.** SAC kept getting faster and less reliable late in training. I select checkpoints with timed laps in which a crash counts as twice the normal lap time.

## Limits

- Everything here is simulation. No policy has driven a physical car.
- The headline speed-up (16.2% and 4.2%) was measured on the simulator's unlimited-grip tyres. The grip-limited result is the more realistic one.
- The grip-limited policy is faster than retuned Pure Pursuit but less reliable: 306 of 320 laps against 160 of 160. 13 of its 14 crashes came at the lowest grip level, 12 of them on the Great Britain track.
- Each result uses one to three training seeds. The grip-limited runs used the same four tracks for training and testing, with different tyre limits.
- Very low grip combined with delay is still unsolved.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[rl,dev]"
pip install --no-deps trajectory-planning-helpers==0.79

pytest                                                          # 31 tests
python scripts/evaluate_rl.py results/models/sac_residual_s*    # lap-time table and learning curves
python scripts/measure_lateral_g.py                             # the check that found the tyre exploit
python scripts/make_paper_figures.py                            # every figure in the report
python scripts/render_videos.py                                 # re-drive and film every scene (needs ffmpeg)
python scripts/train.py --algo sac --mode residual --steps 500000 --n-envs 3
```

| Folder | Contents |
|---|---|
| `f1tenth_rl/` | Simulator wrapper, racelines, Pure Pursuit, MPC, RL environment, safety filter, tyre models |
| `scripts/` | Training, evaluation, figures and videos |
| `results/` | Trained policies and per-lap CSV files behind every number |
| `ros/` | ROS 2 node, launch files and recording script |
| `docs/` | Project page and [detailed experiment notes](docs/EXPERIMENTS.md) |
| `paper/` | [Report](paper/corl/report.pdf) with its LaTeX source |

## References

Numbers match the project page.

1. <a id="ref-1"></a>[F1TENTH: An Open-source Evaluation Environment for Continuous Control and Reinforcement Learning](https://proceedings.mlr.press/v123/o-kelly20a.html). M. O'Kelly, H. Zheng, D. Karthik, R. Mangharam. PMLR 123, 2020.
2. <a id="ref-2"></a>[Minimum Curvature Trajectory Planning and Control for an Autonomous Race Car](https://portal.fis.tum.de/en/publications/minimum-curvature-trajectory-planning-and-control-for-an-autonomo/). A. Heilmeier, A. Wischnewski, L. Hermansdorfer, et al. Vehicle System Dynamics 58(10), 2020.
3. <a id="ref-3"></a>[Implementation of the Pure Pursuit Path Tracking Algorithm](https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/). R. C. Coulter. CMU-RI-TR-92-01, 1992.
4. <a id="ref-4"></a>[Super-Human Performance in Gran Turismo Sport Using Deep Reinforcement Learning](https://arxiv.org/abs/2008.07971). F. Fuchs, Y. Song, E. Kaufmann, D. Scaramuzza, P. Dürr. IEEE RA-L 2021.
5. <a id="ref-5"></a>[Outracing Champion Gran Turismo Drivers with Deep Reinforcement Learning](https://www.nature.com/articles/s41586-021-04357-7). P. R. Wurman, S. Barrett, K. Kawamoto, et al. Nature 602, 2022.
6. <a id="ref-6"></a>[Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201). T. Johannink, S. Bahl, A. Nair, et al. ICRA 2019.
7. <a id="ref-7"></a>[Residual Policy Learning](https://arxiv.org/abs/1812.06298). T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling. arXiv 2018.
8. <a id="ref-8"></a>[Residual Policy Learning for Vehicle Control of Autonomous Racing Cars](https://arxiv.org/abs/2302.07035). R. Trumpp, D. Hoornaert, M. Caccamo. IEEE IV 2023.
9. <a id="ref-9"></a>[Drive Fast, Learn Faster: On-Board RL for High Performance Autonomous Racing](https://arxiv.org/abs/2505.07321). B. Hildisch, E. Ghignone, N. Baumann, et al. RLJ 2025.
10. <a id="ref-10"></a>[Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://arxiv.org/abs/1801.01290). T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. ICML 2018.
11. <a id="ref-11"></a>[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. arXiv 2017.
12. <a id="ref-12"></a>[Stable-Baselines3: Reliable Reinforcement Learning Implementations](https://jmlr.org/papers/v22/20-1364.html). A. Raffin, A. Hill, A. Gleave, et al. JMLR 2021.
13. <a id="ref-13"></a>[A Predictive Safety Filter for Learning-Based Control of Constrained Nonlinear Dynamical Systems](https://arxiv.org/abs/1812.05506). K. P. Wabersich, M. N. Zeilinger. Automatica 129, 2021.
14. <a id="ref-14"></a>[Safe Reinforcement Learning with Nonlinear Dynamics via Model Predictive Shielding](https://arxiv.org/abs/1905.10691). O. Bastani. ACC 2021.
15. <a id="ref-15"></a>[Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). J. Tobin, R. Fong, A. Ray, et al. IROS 2017.
16. <a id="ref-16"></a>[Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537). X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel. ICRA 2018.
17. <a id="ref-17"></a>[Learning Quadrupedal Locomotion over Challenging Terrain](https://arxiv.org/abs/2010.11251). J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter. Science Robotics 2020.
18. <a id="ref-18"></a>[A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686). S. Ross, G. Gordon, D. Bagnell. AISTATS 2011.
19. <a id="ref-19"></a>[CommonRoad: Composable Benchmarks for Motion Planning on Roads](https://mediatum.ub.tum.de/node?id=1379638). M. Althoff, M. Koschi, S. Manzinger. IEEE IV 2017.
20. <a id="ref-20"></a>[Unifying F1TENTH Autonomous Racing: Survey, Methods and Benchmarks](https://arxiv.org/abs/2402.18558). B. D. Evans, R. Trumpp, M. Caccamo, et al. arXiv 2024.
21. <a id="ref-21"></a>[The Surprising Creativity of Digital Evolution](https://arxiv.org/abs/1803.03453). J. Lehman, J. Clune, D. Misevic, et al. Artificial Life 26(2), 2020.
22. <a id="ref-22"></a>[Defining and Characterizing Reward Hacking](https://proceedings.neurips.cc/paper_files/paper/2022/file/3d719fee332caa23d5038b8a90e81796-Paper-Conference.pdf). J. Skalse, N. Howe, D. Krasheninnikov, D. Krueger. NeurIPS 2022.
23. <a id="ref-23"></a>Seitenkräfte am rollenden Luftreifen. E. Fiala. VDI Zeitschrift 96, 1954.
24. <a id="ref-24"></a>[Tire and Vehicle Dynamics](https://shop.elsevier.com/books/tire-and-vehicle-dynamics/pacejka/978-0-08-097016-5). H. B. Pacejka. Butterworth-Heinemann, 3rd ed., 2012.
25. <a id="ref-25"></a>[Robot Operating System 2: Design, Architecture, and Uses in the Wild](https://arxiv.org/abs/2211.07752). S. Macenski, T. Foote, B. Gerkey, C. Lalancette, W. Woodall. Science Robotics 2022.

## Credits

Built on [f1tenth_gym](https://github.com/f1tenth/f1tenth_gym), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and TUM's [trajectory_planning_helpers](https://github.com/TUMFTM/trajectory_planning_helpers). Maps and protocol come from [Unifying F1TENTH Autonomous Racing](https://arxiv.org/abs/2402.18558). The website uses Barlow and Source Serif 4 ([licences](docs/fonts)). Code is MIT; the maps are Apache-2.0 ([notice](maps/NOTICE)).
