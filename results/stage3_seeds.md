Friction = 1 x nominal (the filter always uses the nominal model). 10 random-start laps per map.

| Controller | filter | crashes | AUT | ESP | GBR | MCO | interventions |
|---|---|---|---|---|---|---|---|
| pure_pursuit_tuned | no | 0/40 | 14.38 | 32.74 | 28.30 | 25.38 |  |
| pure_pursuit_tuned | yes | 0/40 | 14.68 | 33.14 | 28.61 | 25.71 | 3.9% of steps |
| pure_pursuit_reckless | no | 40/40 | DNF | DNF | DNF | DNF |  |
| pure_pursuit_reckless | yes | 0/40 | 14.23 | 32.67 | 28.17 | 25.24 | 16.1% of steps |
| sac_residual_tunedbase_s1 | no | 4/40 | 12.87 | 30.38 (80%) | 25.99 (80%) | 23.03 |  |
| sac_residual_tunedbase_s1 | yes | 0/40 | 13.46 | 31.60 | 26.79 | 23.80 | 9.7% of steps |
| sac_residual_tunedbase_s2 | no | 9/40 | 13.02 | 30.48 (10%) | 26.46 | 23.50 |  |
| sac_residual_tunedbase_s2 | yes | 0/40 | 13.42 | 31.52 | 27.22 | 23.97 | 9.1% of steps |
| sac_residual_tunedbase_filter_s1 | no | 30/40 | DNF | DNF | DNF | 23.15 |  |
| sac_residual_tunedbase_filter_s1 | yes | 0/40 | 13.39 | 31.70 | 26.98 | 23.73 | 9.5% of steps |
| sac_residual_tunedbase_filter_s2 | no | 26/40 | 12.93 (60%) | DNF | DNF | 23.35 (80%) |  |
| sac_residual_tunedbase_filter_s2 | yes | 0/40 | 13.41 | 31.72 | 26.96 | 23.91 | 9.2% of steps |
