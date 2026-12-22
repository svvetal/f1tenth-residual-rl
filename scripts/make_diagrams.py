"""Draw the workflow diagrams used by the README and the project page (docs/img/*.svg)."""

import base64

from f1tenth_rl.track import REPO_ROOT

INK, MUTED, RULE = "#17191c", "#555b63", "#7d828a"
RED, TEAL = "#c41230", "#0c7f8e"
FONT = "Barlow, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
# box styles: (fill, border). Red = learned, white = classical / simulator, teal = safety
STYLE = {"plain": ("#ffffff", "#a4a9b0"), "learned": ("#fbecee", RED), "safe": ("#e8f4f6", TEAL)}


def font_face():
    """Barlow inside the file: an SVG shown through <img> cannot use the page's fonts."""
    fonts = REPO_ROOT / "docs" / "fonts"
    return "".join(f"@font-face{{font-family:Barlow;font-weight:{w};src:url(data:font/woff2;base64,"
                   f"{base64.b64encode((fonts / f'Barlow-{n}.woff2').read_bytes()).decode()})}}"
                   for w, n in ((400, "Regular"), (500, "Medium"), (600, "SemiBold")))


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h = w, h
        self.parts = [f'<rect width="{w}" height="{h}" fill="#f4f5f6"/>']
        self.title = title

    def box(self, x, y, w, h, head, lines=(), style="plain"):
        fill, border = STYLE[style]
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}" stroke="{border}" '
                          'stroke-width="1.5"/>')
        y0 = y + h / 2 - 9.5 * len(lines) + 6
        self.text(x + w / 2, y0, head, 17, INK, 600)
        for k, s in enumerate(lines):
            self.text(x + w / 2, y0 + 21 + 19 * k, s, 14, MUTED)

    def text(self, x, y, s, size=14, color=MUTED, weight=400, anchor="middle"):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}">{s}</text>')

    def arrow(self, pts, color=RULE, dash=False):
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                          f'marker-end="url(#a{color[1:]})"' + (' stroke-dasharray="6 5"' if dash else "") + "/>")

    def save(self, name):
        heads = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                        f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{c}"/></marker>'
                        for c in (RULE, RED, TEAL))
        out = REPO_ROOT / "docs" / "img" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                       f'aria-label="{self.title}" font-family="{FONT}"><title>{self.title}</title>'
                       f"<defs><style>{font_face()}</style>{heads}</defs>{''.join(self.parts)}</svg>\n")
        print("wrote", out)


def control():
    s = Svg(1120, 400, "Control loop: Pure Pursuit plus a learned residual, checked by a safety filter")
    s.box(30, 50, 180, 84, "Raceline", ["minimum curvature,", "planned offline"])
    s.box(270, 50, 200, 84, "Pure Pursuit", ["classical tracker"])
    s.box(270, 226, 200, 84, "SAC policy", ["2 × 256 network"], "learned")
    s.parts.append('<circle cx="560" cy="180" r="24" fill="#fff" stroke="#a4a9b0" stroke-width="1.5"/>')
    s.text(560, 188, "+", 26, INK, 500)
    s.box(650, 138, 200, 84, "Safety filter", ["simulates 1.5 s ahead"], "safe")
    s.box(910, 138, 180, 84, "Car", ["100 Hz dynamics"])
    s.arrow([(210, 92), (268, 92)])
    s.arrow([(470, 92), (560, 92), (560, 154)])
    s.text(570, 84, "steering, speed", 14, MUTED, anchor="start")
    s.arrow([(470, 268), (560, 268), (560, 206)], RED)
    s.text(570, 284, "small correction", 14, INK, 500, "start")
    s.text(570, 303, "steering ±0.10 rad, speed ±2 m/s", 14, MUTED, anchor="start")
    s.arrow([(584, 180), (648, 180)])
    s.arrow([(850, 180), (908, 180)], TEAL)
    s.arrow([(1000, 222), (1000, 360), (370, 360), (370, 312)])
    s.arrow([(240, 360), (240, 118), (268, 118)])
    s.parts.append(f'<path d="M370 360 L240 360" stroke="{RULE}" stroke-width="2" fill="none"/>')
    s.text(700, 350, "LiDAR, speed, yaw rate, slip, raceline ahead: 25 times a second")
    s.save("control-loop.svg")


def training():
    s = Svg(1120, 330, "Training loop: drive, score, store, learn")
    y, w, h = 60, 230, 92
    s.box(30, y, w, h, "1. Drive", ["random track and start,", "Pure Pursuit + residual"])
    s.box(310, y, w, h, "2. Score", ["+ progress, − crash,", "− large or jerky corrections"])
    s.box(590, y, w, h, "3. Store", ["replay buffer of", "500,000 transitions"])
    s.box(870, y, 220, h, "4. Learn", ["SAC updates two critics,", "then the actor"], "learned")
    for x in (260, 540, 820):
        s.arrow([(x, y + h / 2), (x + 48, y + h / 2)])
    s.arrow([(980, 152), (980, 210), (145, 210), (145, 154)], RED)
    s.text(562, 200, "updated policy drives again", 14, INK, 500)
    s.box(310, 244, 510, 58, "Every 25,000 steps: timed laps on all four tracks", ["keep the checkpoint with the best score"])
    s.arrow([(980, 210), (980, 273), (822, 273)], RULE, True)
    s.save("training-loop.svg")


def safety():
    s = Svg(1120, 270, "Safety filter: simulate the command, then a backup, and only allow it if the car stays clear")
    s.box(30, 90, 190, 88, "Proposed command", ["base + residual"])
    s.box(280, 90, 270, 88, "Simulate 1.5 s ahead", ["this command for one step,", "then the slow backup"], "safe")
    s.box(610, 90, 200, 88, "Clear of walls?", ["at least 8 cm margin"], "safe")
    s.box(900, 30, 190, 76, "Send it", ["policy keeps racing"])
    s.box(900, 164, 190, 76, "Send backup", ["slowed Pure Pursuit"])
    s.arrow([(220, 134), (278, 134)])
    s.arrow([(550, 134), (608, 134)])
    s.arrow([(810, 118), (855, 118), (855, 68), (898, 68)], TEAL)
    s.arrow([(810, 150), (855, 150), (855, 202), (898, 202)], RULE)
    s.text(846, 62, "yes", 14, INK, 600, "end")
    s.text(846, 218, "no", 14, INK, 600, "end")
    s.save("safety-filter.svg")


if __name__ == "__main__":
    control()
    training()
    safety()
