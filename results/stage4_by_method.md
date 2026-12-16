| Method | seeds | nominal | mu 0.8 | mu 0.65 | mu 0.5 | delay 40 ms | delay 80 ms | delay 120 ms | noise high | mu 0.7 + 80 ms + noise |
|---|---|---|---|---|---|---|---|---|---|---|
| Pure Pursuit (Stage 1) | 1 | 20 | 20 | 0 | 0 | 20 | 2 | 0 | 20 | 0 |
| Pure Pursuit (tuned) | 1 | 20 | 1 | 0 | 0 | 7 | 0 | 0 | 20 | 0 |
| SAC, nominal training | 1 | 20 | 15 | 0 | 0 | 16 | 0 | 0 | 20 | 0 |
| SAC + DR (±2 m/s residual) | 1 | 20 | 15 | 5 | 0 | 20 | 16 | 0 | 20 | 2 |
| SAC + DR + 4-frame history (±2 m/s) | 1 | 20 | 19 | 7 | 0 | 20 | 14 | 0 | 20 | 14 |
| Privileged teacher (±2 m/s) | 1 | 20 | 15 | 9 | 0 | 16 | 16 | 0 | 18 | 6 |
| Recurrent PPO + DR (±2 m/s) | 1 | 19 | 5 | 0 | 0 | 19 | 1 | 0 | 19 | 1 |
| Recurrent PPO + DR (scaling) | 1 | 20 | 17 | 0 | 0 | 20 | 17 | 0 | 19 | 12 |
| SAC + DR (scaling residual) | 2 | 20.0 (20–20) | 18.0 (16–20) | 9.5 (9–10) | 1.5 (1–2) | 20.0 (20–20) | 13.0 (12–14) | 0.0 (0–0) | 20.0 (20–20) | 8.0 (8–8) |
| SAC + DR + 4-frame history (scaling) | 3 | 19.7 (19–20) | 14.7 (10–19) | 8.3 (6–11) | 0.0 (0–0) | 20.0 (20–20) | 19.7 (19–20) | 0.0 (0–0) | 19.7 (19–20) | 6.7 (3–9) |
| Privileged teacher (scaling) | 1 | 20 | 14 | 10 | 6 | 20 | 14 | 0 | 19 | 8 |
| GRU student, distilled (scaling) | 1 | 20 | 20 | 10 | 0 | 20 | 14 | 0 | 20 | 8 |

Nominal lap time vs Stage 1 Pure Pursuit (finished laps):
- Pure Pursuit (Stage 1): 1.000
- Pure Pursuit (tuned): 0.874
- Recurrent PPO + DR (±2 m/s): 0.881
- Recurrent PPO + DR (scaling): 0.928
- SAC, nominal training: 0.835
- SAC + DR (±2 m/s residual): 0.861
- SAC + DR + 4-frame history (±2 m/s): 0.830
- SAC + DR + 4-frame history (scaling): 0.842
- Privileged teacher (±2 m/s): 0.836
- Privileged teacher (scaling): 0.819
- GRU student, distilled (scaling): 0.819
- SAC + DR (scaling residual): 0.864
