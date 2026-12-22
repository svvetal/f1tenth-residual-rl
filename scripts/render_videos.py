# ruff: noqa: C408 (scene tables read better as dict(...))
"""Render the result videos on the project page (docs/media/*.mp4) from the saved policies.

    python scripts/render_videos.py                 # every scene
    python scripts/render_videos.py race filter     # some of them

Each scene re-runs its laps in the simulator, so a video always shows what the checkpoints in
``results/models`` really do. All cars in a race scene drive separately from the same standing
start and are drawn together. Cars on the full-track map are drawn enlarged; the close-up is to
scale. Needs ffmpeg. Also writes a poster frame and prints every lap time.
"""

import argparse
import json
import subprocess
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.safety import FilteredController
from f1tenth_rl.sim import Conditions, RaceSim
from f1tenth_rl.track import REPO_ROOT, Track
from f1tenth_rl.tyre_models import TyreModel, use_tyre_model

OUT = REPO_ROOT / "docs" / "media"
MODELS = REPO_ROOT / "results" / "models"
W, H, FPS = 1280, 720, 25  # one frame per control step: real time

PAPER, INK, MUTED, RULE = (244, 245, 246), (23, 25, 28), (98, 103, 110), (208, 211, 215)
GRAY, AMBER, RED, TEAL = (125, 130, 138), (201, 134, 0), (196, 18, 48), (15, 143, 160)
FONTS = "/usr/share/fonts/truetype/barlow/Barlow-{}.ttf"  # Barlow, SIL Open Font License

REAL_TYRE = TyreModel(D=1.5, slide=0.8, friction_circle=True)
PP, TUNED = {}, {"speed_scale": 2.0, "friction_limit": 1.5}
GRIP_TUNED = {"speed_scale": 0.9, "friction_limit": 1.1}  # scripts/tune_pure_pursuit.py --grip-limited
RECKLESS = {"speed_scale": 2.0, "friction_limit": 3.0}

# scene: kind, title, subtitle, track, start [m], tyres, conditions, cars = (label, colour, controller, filter)
SCENES = {
    "race": dict(kind="race", title="Same start, three controllers", sub="Great Britain (GBR) · nominal simulator",
                 track="gbr", cars=[("Pure Pursuit", GRAY, PP, False), ("Tuned Pure Pursuit", AMBER, TUNED, False),
                                    ("Residual SAC", RED, "sac_residual_s1", False)]),
    "residual": dict(kind="inside", title="What the policy adds", sub="Residual SAC · Monaco (MCO)", track="mco",
                     cars=[("Residual SAC", RED, "sac_residual_s1", False)]),
    "filter": dict(kind="race", title="The safety filter at work",
                   sub="Austria (AUT) · same over-aggressive tracker, with and without the filter", track="aut",
                   cars=[("Without filter", GRAY, RECKLESS, False), ("With safety filter", TEAL, RECKLESS, True)]),
    "delay": dict(kind="race", title="80 ms of unexpected actuation delay", sub="Great Britain (GBR) · no filter",
                  track="gbr", cond=Conditions(delay_steps=2),
                  cars=[("Pure Pursuit", GRAY, PP, False), ("SAC, one frame", AMBER, "sac_residual_s1", False),
                        ("SAC, 4-frame history", RED, "sac_residual_dr_h4_scale_s2", False)]),
    "grip": dict(kind="race", title="When the tyres can run out of grip",
                 sub="Great Britain (GBR) · 1.6 g limit, sliding, friction circle", track="gbr", tyre=REAL_TYRE,
                 cars=[("Pure Pursuit, retuned", GRAY, GRIP_TUNED, False),
                       ("SAC, unlimited grip", AMBER, "sac_residual_s1", False),
                       ("SAC, grip-limited", RED, "sac_residual_scale_grip_s1", False)]),
}


# ------------------------------------------------------------------ simulate
def controller(spec, filt):
    if isinstance(spec, dict):
        ctrl = PurePursuit(PurePursuitConfig(**spec))
    else:
        from f1tenth_rl.rl import PolicyController

        ctrl = PolicyController.load(MODELS / spec)
    return FilteredController(ctrl) if filt else ctrl


def simulate(scene):
    """Drive one lap per car; returns a list of dicts of per-step arrays."""
    use_tyre_model(scene.get("tyre"))
    track, cond, laps = Track(scene["track"]), scene.get("cond", Conditions()), []
    for label, color, spec, filt in scene["cars"]:
        sim, ctrl, base = RaceSim(track), controller(spec, filt), PurePursuit()
        sim.set_conditions(cond)
        state, info = sim.reset(s0=scene.get("start", 0.0))
        ctrl.reset(track)
        base.reset(track)
        rec = {k: [] for k in ("pose", "v", "scan", "base", "cmd", "stop", "plan", "s")}
        while True:
            rec["pose"].append(state.pose)
            rec["v"].append(state.v)
            rec["scan"].append(state.scan[::12].copy())
            rec["s"].append(info.progress)
            if info.done:
                break
            rec["base"].append(base.act(state))
            cmd = ctrl.act(state)
            rec["cmd"].append(cmd)
            if filt:
                rec["stop"].append(ctrl.interventions[-1])
                ctrl.filter.min_clearance(state, cmd, record=True)
                rec["plan"].append(ctrl.filter.last_rollout)
            state, info = sim.step(*cmd)
        sim.close()
        rec = {k: (v if k == "plan" else np.asarray(v)) for k, v in rec.items()}
        rec.update(label=label, color=color, crashed=bool(info.collision),
                   time=float(info.t) if info.lap_complete else None, progress=float(info.progress))
        laps.append(rec)
    return track, laps


# ---------------------------------------------------------------------- draw
@lru_cache(maxsize=4096)
def text_mask(s, size, weight):
    font = ImageFont.truetype(FONTS.format(weight), size)
    l, t, r, b = font.getbbox(s, anchor="ls")
    im = Image.new("L", (max(r - l, 1) + 2, b - t + 2))
    ImageDraw.Draw(im).text((1 - l, 1 - t), s, fill=255, font=font, anchor="ls")
    return np.asarray(im), t, r - l


def text(img, s, x, y, size=20, color=INK, weight="Regular", right=False):
    """Draw with the baseline at y; x is the left edge, or the right edge with ``right``."""
    m, top, w = text_mask(s, size, weight)
    x0, y0 = int(x - w if right else x), int(y + top)
    roi = img[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
    a = m[:roi.shape[0], :roi.shape[1], None].astype(np.uint16)
    roi[:] = (roi * (255 - a) + np.array(color, np.uint16) * a) // 255


def poly(img, pts, color, width=2, closed=False):
    cv2.polylines(img, [np.round(np.asarray(pts) * 16).astype(np.int32)], closed, color, width, cv2.LINE_AA, 4)


def car_shape(img, view, pose, color, scale):
    L, Wd = 0.58 * scale, 0.31 * scale
    box = np.array([[L / 2, 0], [L / 4, Wd / 2], [-L / 2, Wd / 2], [-L / 2, -Wd / 2], [L / 4, -Wd / 2]])
    c, s = np.cos(pose[2]), np.sin(pose[2])
    pts = np.round(view(box @ np.array([[c, s], [-s, c]]) + pose[:2]) * 16).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA, 4)
    cv2.polylines(img, [pts], True, (255, 255, 255), 1, cv2.LINE_AA, 4)


def cross(img, p, r=11):
    x, y = p
    for d in (1, -1):
        poly(img, [[x - r, y - r * d], [x + r, y + r * d]], INK, 4)


class MapView:
    """The whole track fitted into a box."""

    def __init__(self, track, box):
        x0, y0, x1, y1 = box
        self.walls = track.boundaries()
        pts = np.vstack(self.walls)
        lo, hi = pts.min(0), pts.max(0)
        self.k = min((x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1]))
        self.c, self.o = (lo + hi) / 2, np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    def __call__(self, p):
        return (np.atleast_2d(p) - self.c) * [self.k, -self.k] + self.o

    def car_scale(self, px):
        """Enlargement that draws a car ``px`` pixels long."""
        return px / (0.58 * self.k)

    def background(self, img, line=2):
        a, b = (np.round(self(w) * 16).astype(np.int32) for w in self.walls)
        cv2.fillPoly(img, [a, b], (255, 255, 255), cv2.LINE_AA, 4)
        for w in (a, b):
            cv2.polylines(img, [w], True, (60, 63, 68), line, cv2.LINE_AA, 4)


class Closeup:
    """A window that follows one car, to scale."""

    def __init__(self, track, box, metres):
        self.x0, self.y0, self.x1, self.y1 = box
        self.k = (self.x1 - self.x0) / metres
        self.walls, self.raceline = track.boundaries(), track.raceline.xy
        self.c = np.zeros(2)

    def __call__(self, p):
        return (np.atleast_2d(p) - self.c) * [self.k, -self.k] + [(self.x1 - self.x0) / 2, (self.y1 - self.y0) / 2]

    def draw(self, img, rec, i, others=()):
        pane = np.full((self.y1 - self.y0, self.x1 - self.x0, 3), PAPER, np.uint8)
        pose = rec["pose"][i]
        self.c = pose[:2] + 1.2 * np.array([np.cos(pose[2]), np.sin(pose[2])])
        cv2.fillPoly(pane, [np.round(self(w) * 16).astype(np.int32) for w in self.walls], (255, 255, 255),
                     cv2.LINE_AA, 4)
        ang = pose[2] + np.linspace(-0.75 * np.pi, 0.75 * np.pi, 1080)[::12]
        r = np.minimum(rec["scan"][i], 10.0)
        hits = self(pose[:2] + r[:, None] * np.column_stack([np.cos(ang), np.sin(ang)]))
        fan = pane.copy()
        cv2.fillPoly(fan, [np.round(np.vstack([self(pose[:2]), hits]) * 16).astype(np.int32)], rec["color"],
                     cv2.LINE_AA, 4)
        pane = cv2.addWeighted(fan, 0.10, pane, 0.90, 0)
        poly(pane, self(self.raceline), (200, 203, 208), 2, True)
        for w in self.walls:
            poly(pane, self(w), (60, 63, 68), 3, True)
        for h, rr in zip(hits, r):
            if rr < 10.0:
                cv2.circle(pane, tuple(np.round(h * 16).astype(int)), 40, rec["color"], -1, cv2.LINE_AA, 4)
        if rec["plan"] and i < len(rec["plan"]):
            poly(pane, self(np.vstack([pose[:2], rec["plan"][i][:, :2]])), AMBER if rec["stop"][i] else TEAL, 4)
        for o in others:
            car_shape(pane, self, o["pose"][min(i, len(o["pose"]) - 1)], o["color"], 1.0)
        poly(pane, self(rec["pose"][max(0, i - 30):i + 1, :2]), rec["color"], 2)
        car_shape(pane, self, pose, rec["color"], 1.0)
        if rec["crashed"] and i == len(rec["pose"]) - 1:
            cross(pane, self(pose[:2])[0], 18)
        img[self.y0:self.y1, self.x0:self.x1] = pane
        cv2.rectangle(img, (self.x0, self.y0), (self.x1 - 1, self.y1 - 1), RULE, 1)


def header(img, scene):
    text(img, scene["title"], 40, 56, 30, INK, "SemiBold")
    text(img, scene["sub"], 40, 86, 18, MUTED)


def race_frames(scene, track, laps):
    n = max(len(r["pose"]) for r in laps)
    follow = laps[-1]
    view, close = MapView(track, (50, 120, 790, 680)), Closeup(track, (840, 380, 1240, 680), 9.0)
    bg = np.full((H, W, 3), PAPER, np.uint8)
    header(bg, scene)
    view.background(bg)
    text(bg, f"Close-up: {follow['label']}, with its LiDAR", 840, 370, 15, MUTED)
    row0, dy = 120, 62
    for k, r in enumerate(laps):
        cv2.rectangle(bg, (840, row0 + k * dy - 14), (854, row0 + k * dy), r["color"], -1)
        text(bg, r["label"], 866, row0 + k * dy, 20, INK, "Medium")
    trail = bg.copy()  # filter interventions stay on the map
    for i in range(n + 2 * FPS):
        for r in laps:
            if len(r["stop"]) > i and r["stop"][i]:
                cv2.circle(trail, tuple(np.round(view(r["pose"][i, :2])[0] * 16).astype(int)), 64, AMBER, -1,
                           cv2.LINE_AA, 4)
        img = trail.copy()
        text(img, f"{min(i, n - 1) / FPS:5.1f} s", 1240, 56, 30, INK, "Medium", right=True)
        for k, r in enumerate(laps):
            j = min(i, len(r["pose"]) - 1)
            ended = i >= len(r["pose"]) - 1
            poly(img, view(r["pose"][max(0, j - 45):j + 1, :2]), r["color"], 3)
            p = view(r["pose"][j, :2])[0]
            car_shape(img, view, r["pose"][j], r["color"], view.car_scale(22))
            y = row0 + k * dy
            if ended and r["crashed"]:
                cross(img, p)
                text(img, f"crashed at {j / FPS:.1f} s", 1240, y, 20, INK, "SemiBold", right=True)
            elif ended:
                text(img, f"{r['time']:.2f} s", 1240, y, 22, INK, "SemiBold", right=True)
            else:
                text(img, f"{r['v'][j]:.1f} m/s", 1240, y, 20, MUTED, right=True)
            cv2.rectangle(img, (840, y + 14), (1240, y + 18), RULE, -1)
            cv2.rectangle(img, (840, y + 14), (840 + int(400 * min(r["s"][j], 1.0)), y + 18), r["color"], -1)
        if len(follow["stop"]):
            stop = i < len(follow["stop"]) and follow["stop"][i]
            text(img, "Filter: backup controller steering" if stop else "Filter: command passes through", 840, 262,
                 18, AMBER if stop else INK, "Medium")
            text(img, "Amber dots: interventions. Line in the close-up: 1.5 s prediction.", 840, 288, 13, MUTED)
        close.draw(img, follow, min(i, len(follow["pose"]) - 1), laps[:-1])
        yield img


def strip(img, box, base, final, i, rng, label, unit, fmt, color):
    """Scrolling 6 s history: the classical command, the final one, and the gap between them."""
    x0, y0, x1, y1 = box
    n = 6 * FPS
    lo = max(0, i - n + 1)
    def yy(v):
        return y1 - (v - rng[0]) / (rng[1] - rng[0]) * (y1 - y0)
    xs = x1 - (i - np.arange(lo, i + 1)) * (x1 - x0) / n
    a = np.column_stack([xs, yy(base[lo:i + 1])])
    b = np.column_stack([xs, yy(final[lo:i + 1])])
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
    lay = img.copy()
    if len(a) > 1:
        cv2.fillPoly(lay, [np.round(np.vstack([a, b[::-1]]) * 16).astype(np.int32)], color, cv2.LINE_AA, 4)
        img[:] = cv2.addWeighted(lay, 0.22, img, 0.78, 0)
        poly(img, a, GRAY, 2)
        poly(img, b, color, 3)
    cv2.rectangle(img, (x0, y0), (x1, y1), RULE, 1)
    text(img, label, x0, y0 - 12, 18, INK, "Medium")
    d = final[i] - base[i]
    text(img, f"residual {fmt.format(d)} {unit}", x1, y0 - 12, 18, INK, "SemiBold", right=True)


def inside_frames(scene, track, laps):
    r = laps[0]
    n = len(r["cmd"])
    close, view = Closeup(track, (40, 116, 740, 680), 12.0), MapView(track, (1090, 30, 1235, 120))
    bg = np.full((H, W, 3), PAPER, np.uint8)
    header(bg, scene)
    view.background(bg, line=1)
    cv2.line(bg, (800, 660), (826, 660), GRAY, 2, cv2.LINE_AA)
    text(bg, "Pure Pursuit command", 834, 666, 16, MUTED)
    cv2.line(bg, (1020, 660), (1046, 660), r["color"], 3, cv2.LINE_AA)
    text(bg, "after the learned residual", 1054, 666, 16, MUTED)
    deg = np.degrees(1.0)
    for i in range(n + 2 * FPS):
        j = min(i, n - 1)
        img = bg.copy()
        close.draw(img, r, j)
        car_shape(img, view, r["pose"][j], r["color"], view.car_scale(14))
        text(img, f"{r['v'][j]:.1f} m/s", 800, 100, 34, INK, "SemiBold")
        text(img, f"lap time {r['time']:.2f} s" if i >= n else f"t = {j / FPS:.1f} s", 950, 100, 20, MUTED)
        strip(img, (800, 180, 1240, 370), r["base"][:, 0] * deg, r["cmd"][:, 0] * deg, j, (-26, 26), "Steering",
              "deg", "{:+.1f}", r["color"])
        strip(img, (800, 440, 1240, 630), r["base"][:, 1], r["cmd"][:, 1], j, (0, 8.6), "Target speed", "m/s",
              "{:+.1f}", r["color"])
        yield img


def render(name):
    warnings.filterwarnings("ignore")
    scene = SCENES[name]
    track, laps = simulate(scene)
    out = OUT / f"{name}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium",
           "-movflags", "+faststart", "-threads", "1", str(out)]
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = (race_frames if scene["kind"] == "race" else inside_frames)(scene, track, laps)
    for i, f in enumerate(frames):
        if i == scene.get("poster", 6 * FPS):
            Image.fromarray(f).save(OUT / f"{name}.jpg", quality=88)
        pipe.stdin.write(f.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError(f"ffmpeg failed on {name}")
    return name, [{"car": r["label"], "lap_time": r["time"], "crashed": r["crashed"],
                   "progress": round(r["progress"], 3)} for r in laps]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", nargs="*", default=list(SCENES))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "laps.json"
    results = json.loads(log.read_text()) if log.exists() else {}
    with ProcessPoolExecutor(args.workers) as ex:
        for name, cars in ex.map(render, args.scenes or list(SCENES)):
            results[name] = cars
            print(name, *(f"{c['car']}: {'crash at %.0f%%' % (100 * c['progress']) if c['crashed'] else c['lap_time']}"
                          for c in cars), sep="\n  ")
    log.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
