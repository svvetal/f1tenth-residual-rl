"""Draw every figure of the CoRL-style report (paper/corl/figures/*.pdf) from the CSVs in results/.

    python scripts/make_paper_figures.py              # all figures
    python scripts/make_paper_figures.py pace grip    # some of them

``teaser`` and ``inside`` re-drive their laps in the simulator; the rest only read results/.
"""

import argparse

import matplotlib as mpl

mpl.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from f1tenth_rl.track import REPO_ROOT

R = REPO_ROOT / "results"
OUT = REPO_ROOT / "paper" / "corl" / "figures"
TRACKS = ["aut", "esp", "gbr", "mco"]
RED, TEAL, AMBER, GRAY, INK, GRID = "#c41230", "#0f8fa0", "#c98600", "#7d828a", "#17191c", "#e3e5e8"
WIDTH = 5.5  # text width of the CoRL template [in]
RAMP = LinearSegmentedColormap.from_list("finish", ["#f4f5f6", "#c3dfe4", "#5fb0bc", "#0c7f8e", "#07505a"])
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Barlow", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "medium", "axes.titlelocation": "left",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555b63", "axes.linewidth": 0.7,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n laps, in percent."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (mid - half), 100 * (mid + half)


def per_track(laps, pp):
    """Mean finished lap per track relative to Pure Pursuit, seeds averaged first."""
    per = laps[laps.completed].groupby(["track", "controller"]).lap_time.mean().groupby("track").mean()
    return per / pp


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"fig_{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def left_title(ax, text):
    """A title that starts at the figure's left edge, above the row labels."""
    ax.annotate(text, (0.004, 1), xycoords=("figure fraction", "axes fraction"), xytext=(0, 5),
                textcoords="offset points", fontsize=8.5, fontweight="medium", annotation_clip=False)


def hbars(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")


def teaser():
    from render_videos import SCENES, simulate

    track, laps = simulate(SCENES["grip"])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.75))
    fig.subplots_adjust(0.0, 0.17, 1.0, 0.84, wspace=0.03)
    cmap = LinearSegmentedColormap.from_list("speed", ["#f3c9cf", "#e0607a", "#c41230", "#5c0415"])
    names = ["Pure Pursuit, retuned", "SAC, unlimited-grip training", "SAC, grip-limited training"]
    for ax, r, name in zip(axes, laps, names):
        for wall in track.boundaries():
            w = np.vstack([wall, wall[:1]])
            ax.plot(*w.T, color="#a4a9b0", lw=0.6)
        p = r["pose"][:, :2]
        lc = LineCollection(np.stack([p[:-1], p[1:]], 1), cmap=cmap, norm=plt.Normalize(0, 8), lw=1.9, capstyle="round")
        lc.set_array(r["v"][:-1])
        ax.add_collection(lc)
        if r["crashed"]:
            ax.plot(*p[-1], "x", color=INK, ms=7, mew=1.8)
        ax.set_title(f"{name}\n" + (f"crashes after {(len(p) - 1) / 25:.1f} s" if r["crashed"] else f"{r['time']:.2f} s"),
                     loc="center", fontsize=8)
        ax.set_aspect("equal")
        ax.axis("off")
    cax = fig.add_axes([0.36, 0.13, 0.28, 0.035])
    cb = fig.colorbar(lc, cax=cax, orientation="horizontal", ticks=[0, 2, 4, 6, 8])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=1)
    fig.text(0.65, 0.147, "speed [m/s]", fontsize=7.5, va="center")
    save(fig, "teaser")


def pace():
    laps, base = pd.read_csv(R / "stage2_laps.csv"), pd.read_csv(R / "baselines_laps.csv")
    s3 = pd.read_csv(R / "stage3_seeds_laps.csv")
    pp = laps[laps.method == "pure_pursuit"].groupby("track").lap_time.mean()
    rows = [("LTV-MPC", base[base.controller.str.contains("mpc")], GRAY),
            ("End-to-end PPO", laps[laps.method == "ppo_e2e"], AMBER),
            ("Tuned Pure Pursuit", laps[laps.method == "pure_pursuit_tuned"], GRAY),
            ("Residual PPO", laps[laps.method == "ppo_residual"], RED),
            ("Residual SAC", laps[laps.method == "sac_residual"], RED),
            ("Residual SAC, tuned\nbase + filter", s3[s3.controller.str.startswith("sac_residual_tunedbase_s") & s3["filter"]],
             RED)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw={"width_ratios": [1, 1.05]})
    marks = dict(zip(TRACKS, "os^D"))
    for i, (_, g, c) in enumerate(rows):
        rel = per_track(g, pp)
        a.hlines(i, rel.min(), rel.max(), color=c, lw=1.2, alpha=0.45)
        for t in TRACKS:
            a.plot(rel[t], i, marks[t], ms=4, mfc="white", mec=c, mew=0.9, label=t.upper() if i == 0 else None)
        a.vlines(rel.mean(), i - 0.3, i + 0.3, color=c, lw=2.4)
        a.text(rel.min() - 0.008, i, f"{rel.mean():.3f}", ha="right", va="center", fontsize=7.5, fontweight="medium")
    a.axvline(1.0, color=INK, lw=0.8, ls=(0, (4, 3)))
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.set_ylim(len(rows) - 0.4, -0.6)
    a.set_xlim(0.72, 1.02)
    a.set_xlabel("Lap time / Pure Pursuit lap time")
    left_title(a, "(a) Lap time by track, bar = mean")
    a.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.25, -0.24), handletextpad=0.1, columnspacing=0.8)
    hbars(a)
    for name, pat, c, ls in (("Residual SAC", "sac_residual_s*", RED, "-"), ("Residual PPO", "ppo_residual_s*", TEAL, "--"),
                             ("End-to-end PPO", "ppo_e2e_s*", AMBER, "-.")):
        runs = []
        for d in sorted((R / "models").glob(pat)):
            df = pd.read_csv(d / "eval_log.csv")
            df["rel"] = df.score / df.track.map(pp)
            m = df.groupby("timesteps").rel.mean().reset_index()
            runs.append(m.rel.rolling(3, min_periods=1).mean())
            b.plot(m.timesteps, runs[-1], color=c, lw=0.7, alpha=0.35)
            steps = m.timesteps
        m = pd.concat(runs, axis=1).dropna().mean(axis=1)
        b.plot(steps[:len(m)], m, color=c, lw=1.6, ls=ls, label=name)
    b.axhline(0.874, color=INK, lw=0.8, ls=(0, (4, 3)))
    b.text(5.2e6, 0.86, "tuned Pure Pursuit", fontsize=7.5, va="top", ha="right")
    b.set_xscale("log")
    b.set_xticks([25e3, 1e5, 5e5, 2e6, 5e6], ["25k", "100k", "500k", "2M", "5M"])
    b.minorticks_off()
    b.set_ylim(0.75, 2.05)
    b.set_xlabel("Driving steps")
    b.set_ylabel("Score (crash = 2.0)")
    b.grid(axis="y")
    b.set_title("(b) Training score, lower is better")
    b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.40, -0.24), handletextpad=0.3, columnspacing=0.7, handlelength=1.4)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, "pace")


def inside():
    from render_videos import SCENES, simulate

    track, laps = simulate(SCENES["residual"])
    r = laps[0]
    n = len(r["cmd"])
    s = r["s"][:n] * track.length
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2.5), sharex=True)
    d = np.degrees(1.0)
    for ax, k, scale, unit, title in ((axes[0], 1, 1, "Target speed [m/s]", "(a) Speed command"),
                                      (axes[1], 0, d, "Steering [deg]", "(b) Steering command")):
        a, b = r["base"][:, k] * scale, r["cmd"][:, k] * scale
        ax.fill_between(s, a, b, color=RED, alpha=0.18, lw=0)
        ax.plot(s, a, color=GRAY, lw=1.0, label="Pure Pursuit alone")
        ax.plot(s, b, color=RED, lw=1.1, label="with the learned residual")
        ax.set_ylabel(unit)
        ax.grid(axis="y")
        ax.set_title(title)
    axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1.01, 0.97))
    axes[1].set_xlabel("Distance along the lap [m]")
    axes[1].set_xlim(0, s[-1])
    fig.tight_layout(pad=0.3, h_pad=0.6)
    save(fig, "inside")


def safety():
    laps = pd.concat([pd.read_csv(R / "stage3_laps.csv"), pd.read_csv(R / "stage3_seeds_laps.csv")])
    laps = laps.drop_duplicates(["track", "controller", "trial", "filter"])
    laps["run"] = laps.controller.str.replace("+filter", "", regex=False)
    fam = laps.run.str.replace(r"_s\d+$", "", regex=True)
    rows = [("Tuned Pure Pursuit", "pure_pursuit_tuned"), ("End-to-end PPO", "ppo_e2e"), ("Residual PPO", "ppo_residual"),
            ("Residual SAC", "sac_residual"), ("Residual SAC, tuned base", "sac_residual_tunedbase"),
            ("Same, trained with the filter", "sac_residual_tunedbase_filter"), ("Reckless Pure Pursuit", "pure_pursuit_reckless")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.2), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    for i, (_, key) in enumerate(rows):
        g = laps[fam == key]
        off, on = g[~g["filter"]], g[g["filter"]]
        for q, c, m, dy in ((off, AMBER, "o", -0.14), (on, TEAL, "s", 0.14)):
            k, n = int(q.collision.sum()), len(q)
            lo, hi = wilson(k, n)
            a.hlines(i + dy, lo, hi, color=c, lw=1.4)
            a.plot(100 * k / n, i + dy, m, color=c, ms=4.5, label={"o": "without filter", "s": "with filter"}[m] if i == 0 else None)
            if m == "o":
                a.text(hi + 2 if hi < 92 else lo - 2, i + dy, f"{k}/{n}", va="center", ha="left" if hi < 92 else "right", fontsize=7.5)
        # paired cost: same start, finished both with and without the filter
        p = on.set_index(["track", "run", "trial"])[["lap_time", "completed"]].join(
            off.set_index(["track", "run", "trial"])[["lap_time", "completed"]], suffixes=("", "_off"))
        p = p[p.completed & p.completed_off]
        if len(p):
            cost = 100 * (p.lap_time / p.lap_time_off - 1)
            b.barh(i, cost.mean(), color=TEAL, height=0.5)
            b.text(cost.mean() + 0.12, i, f"{cost.mean():.1f}%", va="center", fontsize=7.5)
        else:
            b.text(0.1, i, "never finishes alone", va="center", fontsize=7.5, color="#555b63")
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.set_ylim(len(rows) - 0.4, -0.6)
    a.set_xlim(-2, 103)
    a.set_xlabel("Laps that crash [%], 95% interval")
    a.legend(loc="upper right", bbox_to_anchor=(1.03, 1.03), handletextpad=0.2)
    left_title(a, "(a) Crashes")
    b.set_xlim(0, 5.2)
    b.set_xlabel("Extra lap time with filter [%]")
    b.set_title("(b) Cost")
    hbars(a)
    hbars(b)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "safety")


def heat(ax, m, rows, cols, fmt="{:.0f}", size=7.5):
    ax.imshow(m, cmap=RAMP, vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=size, color="white" if m[i, j] > 62 else INK)
    ax.set_xticks(range(m.shape[1]), cols)
    ax.set_yticks(range(m.shape[0]), rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(m.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(m.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


H4 = [f"sac_residual_dr_h4_scale_s{i}" for i in range(3)]
STUDENT = "sac_residual_dr_priv_scale_s0_student"


def robust():
    laps = pd.concat([pd.read_csv(R / "stage4_laps.csv"), pd.read_csv(R / "stage4_rppo_scale_laps.csv")])
    laps = laps.drop_duplicates(["track", "controller", "trial", "condition"])
    cond = [("nominal", "nominal"), ("mu 0.8", "80%\ngrip"), ("mu 0.65", "65%\ngrip"), ("mu 0.5", "50%\ngrip*"),
            ("delay 40 ms", "+40 ms\ndelay"), ("delay 80 ms", "+80 ms\ndelay"), ("delay 120 ms", "+120 ms\ndelay*"),
            ("noise high", "sensor\nnoise"), ("mu 0.7 + 80 ms + noise", "com-\nbined")]
    rows = [("Pure Pursuit", ["pure_pursuit"]), ("Tuned Pure Pursuit", ["pure_pursuit_tuned"]),
            ("Residual SAC, no randomisation", ["sac_residual_s1"]),
            ("+ randomisation (2 seeds)", ["sac_residual_dr_scale_s0", "sac_residual_dr_scale_s1"]),
            ("+ 4-frame history (3 seeds)", H4), ("Recurrent PPO", ["rppo_residual_dr_scale_s0"]),
            ("Privileged teacher", ["sac_residual_dr_priv_scale_s0"]), ("GRU student", [STUDENT])]
    m = np.array([[100 * laps[laps.method.isin(ms) & (laps.condition == c)].completed.mean() for c, _ in cond] for _, ms in rows])
    print(pd.DataFrame(m, [r[0] for r in rows], [c for c, _ in cond]).round(1).to_string())
    fig, ax = plt.subplots(figsize=(WIDTH, 2.15))
    heat(ax, m, [r[0] for r in rows], [c for _, c in cond])
    fig.tight_layout(pad=0.3)
    save(fig, "robust")


def transfer():
    laps = pd.concat([pd.read_csv(R / "stage5_unseen_laps.csv"), pd.read_csv(R / "stage5_unseen_rppo_laps.csv")])
    pp = laps[(laps.method == "pure_pursuit") & (laps.condition == "nominal")]
    pp = pp[pp.completed].groupby("track").lap_time.mean()
    rows = [("Pure Pursuit", ["pure_pursuit"], GRAY), ("Tuned Pure Pursuit", ["pure_pursuit_tuned"], GRAY),
            ("End-to-end PPO", ["ppo_e2e_s0"], AMBER), ("Residual SAC", ["sac_residual_s0", "sac_residual_s1"], RED),
            ("+ randomisation, history", H4, RED), ("GRU student", [STUDENT], RED)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, (_, ms, c) in enumerate(rows):
        for suffix, mark, dy in (("", "o", -0.17), ("+filter", "s", 0.17)):
            g = laps[laps.method.isin([m + suffix for m in ms]) & (laps.condition == "nominal")]
            rel = per_track(g, pp).mean()
            a.plot(rel, i + dy, mark, color=c, ms=4.5, mfc=c if suffix else "white")
            pct = f"{100 * g.completed.mean():.0f}%"
            a.text(rel + (0.006 if suffix else -0.006), i + dy, pct, va="center", ha="left" if suffix else "right", fontsize=7)
    a.plot([], [], "o", mfc="white", color=INK, ms=4.5, label="no filter")
    a.plot([], [], "s", color=INK, ms=4.5, label="with filter")
    a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.2, -0.32), handletextpad=0.1, columnspacing=0.8)
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.set_ylim(len(rows) - 0.4, -0.6)
    a.set_xlim(0.872, 1.035)
    a.set_xlabel("Lap time / Pure Pursuit lap time")
    left_title(a, "(a) Unseen tracks, label = laps finished")
    hbars(a)
    st = pd.read_csv(R / "stage5_stress_laps.csv")
    cond = {c: next(x for x in st.condition.unique() if x.startswith(c)) for c in
            ("steer offset 3", "motor gain 1.1", "payload +30% + mu")}
    fr = [("Tuned PP", ["pure_pursuit_tuned"]), ("Residual SAC", ["sac_residual_s1"]),
          ("SAC, tuned base", ["sac_residual_tunedbase_s1"]), ("+ rand., history", H4), ("GRU student", [STUDENT])]
    m = np.array([[100 * st[st.method.isin([x + f for x in ms]) & (st.condition == c)].completed.mean()
                   for c in cond.values() for f in ("", "+filter")] for _, ms in fr])
    print(pd.DataFrame(m, [r[0] for r in fr]).round(1).to_string())
    heat(b, m, [r[0] for r in fr], ["alone", "filter"] * 3)
    for j, t in enumerate(("steer +3°", "motor ×1.1", "payload mix")):
        b.text(2 * j + 0.5, -1.25, t, ha="center", fontsize=7.5, fontweight="medium")
        if j:
            b.axvline(2 * j - 0.5, color="white", lw=5)
    b.set_title("(b) Faults, laps finished [%]", x=-0.42, pad=25)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "transfer")


def fiala(t, C, D):
    return np.where(np.abs(t) >= 3 * D / C, D * np.sign(t),
                    C * t - C**2 * np.abs(t) * t / (3 * D) + C**3 * t**3 / (27 * D**2))


def tyres():
    from f1tenth_rl.sim import VEHICLE_PARAMS as P

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.2), gridspec_kw={"width_ratios": [1, 1.1]})
    al = np.linspace(0, 0.6, 300)
    a.plot(np.degrees(al), P["mu"] * P["C_Sf"] * al, color=GRAY, lw=1.6)
    a.text(20.5, 2.55, "gym tyre:\nno limit", fontsize=7.5, color="#555b63", ha="left")
    for D, ls in ((2.0, ":"), (1.5, "-"), (1.25, "--")):
        y = P["mu"] * fiala(np.tan(al), P["C_Sf"], D)
        a.plot(np.degrees(al), y, color=TEAL, lw=1.5, ls=ls)
        a.text(35, y[-1], f"{P['mu'] * D:.1f} g", fontsize=7.5, va="center")
    a.set_xlim(0, 34.4)
    a.set_ylim(0, 3.2)
    a.set_xlabel("Tyre slip angle [deg]")
    a.set_ylabel("Lateral force / load")
    a.set_title("(a) Tyre models")
    a.grid(axis="y")
    df = pd.read_csv(R / "lateral_accel.csv")
    hc = [c for c in df if c.startswith("h") and c[1:].replace(".", "").isdigit()]
    edges = np.array([float(c[1:]) for c in hc])
    gym = df[df.tyres == "gym"]
    for name, c, ls in (("Pure Pursuit", GRAY, "-"), ("Tuned Pure Pursuit", GRAY, "--"), ("Residual SAC", AMBER, "-"),
                        ("SAC, grip-limited", RED, "-")):
        h = gym[gym.controller == name][hc].sum().to_numpy()
        b.plot(edges, 100 * h[::-1].cumsum()[::-1] / h.sum(), color=c, ls=ls, lw=1.6, label=name)
    b.axvline(P["mu"], color=INK, lw=0.8, ls=(0, (4, 3)))
    b.text(P["mu"] + 0.06, 45, "1.05 g: nominal friction", fontsize=7.5)
    b.set_xlim(0, 3.5)
    b.set_ylim(0, 100)
    b.set_xlabel("Lateral acceleration [g]")
    b.set_ylabel("Share of lap above it [%]")
    b.set_title("(b) Cornering on the gym's tyres")
    b.grid(axis="y")
    b.legend(loc="upper right", bbox_to_anchor=(1.03, 1.03))
    fig.tight_layout(pad=0.3, w_pad=1.6)
    save(fig, "tyres")


def grip():
    laps = pd.read_csv(R / "stage7_grip_laps.csv")
    pp = laps[(laps.method == "pure_pursuit") & laps.tyres.str.startswith("linear")].groupby("track").lap_time.mean()
    cols = [("linear (training model)", "gym"), ("Fiala, ceiling 2.0", "2.1 g"), ("Fiala, ceiling 1.5", "1.6 g"),
            ("Fiala, ceiling 1.25", "1.3 g"), ("Fiala 1.5 + sliding 0.8 + friction circle", "1.6 g,\nslides")]
    rows = [("Pure Pursuit", ["pure_pursuit"], GRAY, "o", "-"), ("Pure Pursuit, retuned", ["pure_pursuit_grip"], INK, "s", "-"),
            ("SAC, unlimited-grip training", ["sac_residual_s0", "sac_residual_s1"], AMBER, "^", "-"),
            ("same + grip-aware filter", ["sac_residual_s0+gripfilter", "sac_residual_s1+gripfilter"], TEAL, "D", "--"),
            ("SAC, grip-limited training", ["sac_residual_scale_grip_s0", "sac_residual_scale_grip_s1"], RED, "o", "-")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for r, (name, ms, c, mk, ls) in enumerate(rows):
        g = laps[laps.method.isin(ms)]
        x = np.arange(len(cols)) + (r - 2) * 0.09
        k = np.array([g[g.tyres == t].completed.sum() for t, _ in cols])
        n = np.array([(g.tyres == t).sum() for t, _ in cols])
        ci = np.array([wilson(*q) for q in zip(k, n)])
        a.vlines(x, ci[:, 0], ci[:, 1], color=c, lw=1.1)
        a.plot(x, 100 * k / n, color=c, marker=mk, ms=4, lw=1.3, ls=ls, label=name)
        if name in ("Pure Pursuit", "Pure Pursuit, retuned", "SAC, grip-limited training"):
            rel = [per_track(g[g.tyres == t], pp).mean() for t, _ in cols]
            b.plot(range(len(cols)), rel, color=c, marker=mk, ms=4, lw=1.3)
            print(name, k.tolist(), np.round(rel, 3))
    for ax in (a, b):
        ax.set_xticks(range(len(cols)), [c for _, c in cols])
        ax.grid(axis="y")
        ax.set_xlabel("Tyre grip limit")
    a.set_ylabel("Laps finished [%]")
    a.set_ylim(-4, 104)
    a.set_title("(a) Reliability, 95% interval")
    b.set_ylabel("Relative lap time")
    b.set_ylim(0.98, 1.13)
    b.set_title("(b) Pace of finished laps")
    fig.legend(*a.get_legend_handles_labels(), ncol=3, loc="lower center", columnspacing=1.4, handlelength=2)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.17, 1, 1))
    save(fig, "grip")


def reward():
    df = pd.read_csv(R / "reward_trace.csv")
    df = df[df.distance <= 179.1]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
    for name, c in (("Pure Pursuit", GRAY), ("Residual SAC", RED)):
        g = df[df.controller == name]
        ax.plot(g.distance, g.progress.rolling(5, center=True, min_periods=1).mean(), color=c, lw=1.2,
                label=f"{name}, progress")
    cost = (g.correction + g.jerk).rolling(5, center=True, min_periods=1).mean()
    ax.fill_between(g.distance, cost, 0, color=AMBER, lw=0, label="Residual SAC, cost of corrections")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set(xlim=(0, 180), ylim=(-0.2, 1.6), xlabel="Distance along the lap [m]", ylabel="Reward per step")
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="lower center", columnspacing=1.4, handlelength=2)
    fig.tight_layout(pad=0.3, rect=(0, 0.12, 1, 1))
    save(fig, "reward")


FIGURES = {f.__name__: f for f in (teaser, pace, inside, safety, robust, transfer, tyres, grip, reward)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=list(FIGURES))
    for name in ap.parse_args().names or list(FIGURES):
        FIGURES[name]()
