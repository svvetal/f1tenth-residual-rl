# rppo_residual_dr_scale_s0: ended at 1.8M of 2M steps

This run ended early. The files are its saved checkpoints:

- `best_model.zip`: 1.6M steps (0.937 of standard Pure Pursuit lap time, every evaluation lap finished on all four
  tracks, nominal and perturbed). The run's best evaluation (0.909) fell between saved checkpoints.
- `final_model.zip`: 1.8M steps (1.403; drops laps on ESP and under perturbation).
- `eval_log.csv`: lap time and completion per track every 25k steps, rebuilt from the training log. The `wall_s`,
  `collision` and `score` columns were not logged and are empty.
