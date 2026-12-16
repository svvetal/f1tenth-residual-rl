Cell = laps finished (of 20) / mean lap time of finished laps relative to nominal Stage 1 Pure Pursuit (lower is faster). * = outside the training range.

| Controller | nominal | mu 0.8 + 40 ms |
|---|---|---|
| pure_pursuit | 13/20 · 1.000 | 8/20 · 1.016 |
| pure_pursuit+filter | 20/20 · 1.002 | 10/20 · 1.022 |
| pure_pursuit_tuned | 10/20 · 0.944 | 5/20 · 0.987 |
| pure_pursuit_tuned+filter | 19/20 · 0.948 | 5/20 · 0.990 |
| sac_residual_s0 | 20/20 · 0.916 | 17/20 · 0.930 |
| sac_residual_s0+filter | 20/20 · 0.928 | 13/20 · 0.954 |
| sac_residual_s1 | 16/20 · 0.924 | 12/20 · 0.948 |
| sac_residual_s1+filter | 20/20 · 0.928 | 6/20 · 0.964 |
| ppo_residual_s0 | 15/20 · 0.920 | 7/20 · 0.935 |
| ppo_residual_s0+filter | 20/20 · 0.929 | 10/20 · 0.954 |
| ppo_e2e_s0 | 19/20 · 0.969 | 2/20 · 1.108 |
| ppo_e2e_s0+filter | 20/20 · 0.985 | 0/20 |
| sac_residual_tunedbase_s1 | 15/20 · 0.903 | 11/20 · 0.928 |
| sac_residual_tunedbase_s1+filter | 20/20 · 0.925 | 4/20 · 0.963 |
| sac_residual_dr_scale_s0 | 20/20 · 0.938 | 19/20 · 0.951 |
| sac_residual_dr_scale_s0+filter | 20/20 · 0.952 | 19/20 · 0.974 |
| sac_residual_dr_h4_scale_s0 | 15/20 · 1.036 | 16/20 · 1.024 |
| sac_residual_dr_h4_scale_s0+filter | 16/20 · 1.041 | 16/20 · 1.045 |
| sac_residual_dr_h4_scale_s1 | 17/20 · 0.911 | 18/20 · 0.921 |
| sac_residual_dr_h4_scale_s1+filter | 20/20 · 0.922 | 19/20 · 0.944 |
| sac_residual_dr_h4_scale_s2 | 20/20 · 0.914 | 17/20 · 0.926 |
| sac_residual_dr_h4_scale_s2+filter | 20/20 · 0.926 | 15/20 · 0.946 |
| sac_residual_dr_priv_scale_s0 | 20/20 · 0.906 | 20/20 · 0.937 |
| sac_residual_dr_priv_scale_s0+filter | 20/20 · 0.918 | 19/20 · 0.953 |
| sac_residual_dr_priv_scale_s0_student | 20/20 · 0.902 | 20/20 · 0.918 |
| sac_residual_dr_priv_scale_s0_student+filter | 20/20 · 0.918 | 11/20 · 0.945 |
