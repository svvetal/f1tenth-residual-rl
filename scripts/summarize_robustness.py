"""Pool seeds in a Stage 4 robustness table: laps finished per condition, mean (min-max) over seeds.

    python scripts/summarize_robustness.py results/stage4b_laps.csv > results/stage4b_by_method.md
"""

import sys

import pandas as pd

LABELS = {
    "pure_pursuit": "Pure Pursuit (Stage 1)",
    "pure_pursuit_tuned": "Pure Pursuit (tuned)",
    "sac_residual": "SAC, nominal training",
    "sac_residual_dr": "SAC + DR (±2 m/s residual)",
    "sac_residual_dr_h4": "SAC + DR + 4-frame history (±2 m/s)",
    "sac_residual_dr_priv": "Privileged teacher (±2 m/s)",
    "rppo_residual_dr": "Recurrent PPO + DR (±2 m/s)",
    "sac_residual_dr_scale": "SAC + DR (scaling residual)",
    "sac_residual_dr_h4_scale": "SAC + DR + 4-frame history (scaling)",
    "sac_residual_dr_priv_scale": "Privileged teacher (scaling)",
    "sac_residual_dr_priv_scale_student": "GRU student, distilled (scaling)",
}


def main(path):
    laps = pd.read_csv(path)
    laps["base"] = laps["method"].str.replace(r"_s\d+(_student)?$", lambda m: m.group(1) or "", regex=True)
    conds = list(dict.fromkeys(laps["condition"]))
    per_seed = laps.groupby(["base", "method", "condition"]).completed.sum().reset_index()
    print("| Method | seeds | " + " | ".join(conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    for base in dict.fromkeys(laps["base"]):
        g = per_seed[per_seed.base == base]
        n = g.method.nunique()
        cells = []
        for c in conds:
            v = g[g.condition == c].completed
            cells.append(f"{v.mean():.0f}" if n == 1 else f"{v.mean():.1f} ({v.min()}–{v.max()})")
        print(f"| {LABELS.get(base, base)} | {n} | " + " | ".join(cells) + " |")
    nom = laps[(laps.condition == "nominal") & laps.completed]
    pp = laps[(laps.method == "pure_pursuit") & (laps.condition == "nominal")].groupby("track").lap_time.mean()
    rel = (nom.lap_time / nom.track.map(pp)).groupby(nom.base).mean()
    print("\nNominal lap time vs Stage 1 Pure Pursuit (finished laps):")
    for b, v in rel.items():
        print(f"- {LABELS.get(b, b)}: {v:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/stage4_laps.csv")
