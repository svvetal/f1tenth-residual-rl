Cell = laps finished of 20 / mean lap time of finished laps relative to Stage 1 Pure Pursuit on the gym's tyres (lower is faster).

| Controller | linear (training model) | Fiala, ceiling 2.0 | Fiala, ceiling 1.5 | Fiala, ceiling 1.25 | Fiala 1.5 + sliding 0.8 + friction circle |
|---|---|---|---|---|---|
| pure_pursuit | 20/20 · 1.000 | 20/20 · 1.009 | 14/20 · 1.014 | 8/20 · 1.020 | 14/20 · 1.018 |
| pure_pursuit_tuned | 20/20 · 0.874 | 0/20 | 0/20 | 0/20 | 0/20 |
| pure_pursuit_tuned+filter | 20/20 · 0.887 | 4/20 · 0.903 | 0/20 | 0/20 | 0/20 |
| sac_residual_s0 | 20/20 · 0.841 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_s1 | 20/20 · 0.836 | 0/20 | 0/20 | 0/20 | 0/20 |
| ppo_residual_s0 | 19/20 · 0.846 | 0/20 | 0/20 | 0/20 | 0/20 |
| ppo_residual_s1 | 19/20 · 0.879 | 0/20 | 0/20 | 0/20 | 0/20 |
| ppo_e2e_s0 | 17/20 · 0.919 | 8/20 · 0.934 | 1/20 · 0.959 | 0/20 | 0/20 |
| sac_residual_tunedbase_s1 | 18/20 · 0.795 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_tunedbase_s2 | 16/20 · 0.803 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_tunedbase_filter_s1+filter | 20/20 · 0.828 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_tunedbase_filter_s2+filter | 20/20 · 0.830 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_scale_s0 | 20/20 · 0.857 | 1/20 · 0.884 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_scale_s1 | 20/20 · 0.871 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_h4_scale_s0 | 20/20 · 0.850 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_h4_scale_s1 | 18/20 · 0.842 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_h4_scale_s2 | 20/20 · 0.834 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_priv_scale_s0 | 20/20 · 0.819 | 0/20 | 0/20 | 0/20 | 0/20 |
| sac_residual_dr_priv_scale_s0_student | 20/20 · 0.818 | 0/20 | 0/20 | 0/20 | 0/20 |
| rppo_residual_dr_s0 | 19/20 · 0.881 | 0/20 | 0/20 | 0/20 | 0/20 |
