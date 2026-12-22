Cell = laps finished per seed, mean (min-max) over seeds / mean lap time of finished laps relative to Stage 1 Pure Pursuit on the gym's tyres (lower is faster).

| Method | seeds | linear (training model) | Fiala, ceiling 2.0 | Fiala, ceiling 1.5 | Fiala, ceiling 1.25 | Fiala 1.5 + sliding 0.8 + friction circle |
|---|---|---|---|---|---|---|
| pure_pursuit | 1 | 20 · 1.000 | 20 · 1.009 | 14 · 1.014 | 8 · 1.020 | 14 · 1.018 |
| pure_pursuit_tuned | 1 | 20 · 0.874 | 0 | 0 | 0 | 0 |
| pure_pursuit_tuned+filter | 1 | 20 · 0.887 | 4 · 0.903 | 0 | 0 | 0 |
| sac_residual | 2 | 20.0 (20-20) · 0.838 | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| ppo_residual | 2 | 19.0 (19-19) · 0.863 | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| ppo_e2e | 1 | 17 · 0.919 | 8 · 0.934 | 1 · 0.959 | 0 | 0 |
| sac_residual_tunedbase | 2 | 17.0 (16-18) · 0.799 | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| sac_residual_tunedbase_filter+filter | 2 | 20.0 (20-20) · 0.829 | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| sac_residual_dr_scale | 2 | 20.0 (20-20) · 0.864 | 0.5 (0-1) · 0.884 | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| sac_residual_dr_h4_scale | 3 | 19.3 (18-20) · 0.842 | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) | 0.0 (0-0) |
| sac_residual_dr_priv_scale | 1 | 20 · 0.819 | 0 | 0 | 0 | 0 |
| sac_residual_dr_priv_scale_student | 1 | 20 · 0.818 | 0 | 0 | 0 | 0 |
| rppo_residual_dr | 1 | 19 · 0.881 | 0 | 0 | 0 | 0 |
