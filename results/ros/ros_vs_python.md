Lap times (s) in f1tenth_gym_ros (ROS 2) vs this repo's Python sim, same controller and start.

| Track | Controller | laps | ROS mean | Python mean | mean diff | max abs diff | finished ROS / Python |
|---|---|---|---|---|---|---|---|
| gbr | pure_pursuit | 4 | 31.90 | 31.96 | -0.06 | 0.08 | 4 / 4 |
| gbr | pure_pursuit_tuned | 1 | 28.16 | 28.28 | -0.12 | 0.12 | 1 / 1 |
| gbr | sac_residual_s1 | 5 | 27.16 | 27.15 | +0.01 | 0.04 | 5 / 5 |
| gbr | sac_residual_tunedbase_s1+filter | 1 | 27.52 | 26.80 | +0.72 | 0.72 | 1 / 1 |
| gbr | sac_residual_dr_priv_scale_s0_student | 1 | 26.72 | 26.68 | +0.04 | 0.04 | 1 / 1 |
| aut | sac_residual_s1 | 4 | 13.69 | 13.65 | +0.04 | 0.08 | 4 / 4 |
| esp | sac_residual_s1 | 4 | 31.76 | 31.73 | +0.03 | 0.12 | 4 / 4 |
| mco | sac_residual_s1 | 4 | 24.00 | 23.95 | +0.05 | 0.16 | 4 / 4 |
| aut | pure_pursuit | 3 | 17.12 | 17.13 | -0.01 | 0.04 | 3 / 3 |
| esp | pure_pursuit | 3 | 36.83 | 36.85 | -0.03 | 0.04 | 3 / 3 |
| mco | pure_pursuit | 3 | 28.83 | 28.88 | -0.05 | 0.08 | 3 / 3 |
