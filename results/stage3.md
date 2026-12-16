Friction = 1 x nominal (the filter always uses the nominal model). 10 random-start laps per map.

| Controller | filter | crashes | AUT | ESP | GBR | MCO | interventions |
|---|---|---|---|---|---|---|---|
| pure_pursuit_tuned | no | 0/40 | 14.38 | 32.74 | 28.30 | 25.38 |  |
| pure_pursuit_tuned | yes | 0/40 | 14.68 | 33.14 | 28.61 | 25.71 | 3.9% of steps |
| pure_pursuit_reckless | no | 40/40 | DNF | DNF | DNF | DNF |  |
| pure_pursuit_reckless | yes | 0/40 | 14.23 | 32.67 | 28.17 | 25.24 | 16.1% of steps |
| sac_residual_s0 | no | 2/40 | 13.90 | 31.70 (80%) | 27.28 | 24.04 |  |
| sac_residual_s0 | yes | 0/40 | 13.95 | 32.30 | 27.55 | 24.34 | 4.1% of steps |
| sac_residual_s1 | no | 0/40 | 13.66 | 31.68 | 27.16 | 23.95 |  |
| sac_residual_s1 | yes | 0/40 | 13.67 | 32.10 | 27.33 | 24.22 | 3.0% of steps |
| ppo_residual_s0 | no | 1/40 | 13.84 (90%) | 31.85 | 27.28 | 24.42 |  |
| ppo_residual_s0 | yes | 0/40 | 13.94 | 32.22 | 27.63 | 24.68 | 4.4% of steps |
| ppo_residual_s1 | no | 1/40 | 14.59 (90%) | 32.76 | 28.33 | 25.44 |  |
| ppo_residual_s1 | yes | 0/40 | 14.61 | 32.87 | 28.53 | 25.55 | 1.8% of steps |
| ppo_e2e_s0 | no | 4/40 | 14.76 (90%) | 34.60 (90%) | 30.15 (90%) | 26.66 (90%) |  |
| ppo_e2e_s0 | yes | 0/40 | 14.94 | 34.82 | 30.20 | 27.05 | 1.1% of steps |
| sac_residual_tunedbase_s1 | no | 4/40 | 12.87 | 30.38 (80%) | 25.99 (80%) | 23.03 |  |
| sac_residual_tunedbase_s1 | yes | 0/40 | 13.46 | 31.60 | 26.79 | 23.80 | 9.7% of steps |
| sac_residual_tunedbase_filter_s1 | no | 30/40 | DNF | DNF | DNF | 23.15 |  |
| sac_residual_tunedbase_filter_s1 | yes | 0/40 | 13.39 | 31.70 | 26.98 | 23.73 | 9.5% of steps |
