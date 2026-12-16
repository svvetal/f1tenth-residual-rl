"""Stage 5: download held-out test tracks and build their racelines.

    python scripts/fetch_unseen_tracks.py                       # default set
    python scripts/fetch_unseen_tracks.py Budapest Monza

Maps come from https://github.com/f1tenth/f1tenth_racetracks. They are GPL-3 licensed,
so they are downloaded into ``maps_unseen/`` (git-ignored) instead of being bundled.
No policy was trained or tuned on these tracks. Each map is stored as
``maps_unseen/<lowercase name>/`` in the same layout as ``maps/``, and gets a
minimum-curvature raceline from the same generator as the training maps.
"""

import argparse
import shutil
import urllib.request

import yaml

from f1tenth_rl.raceline import RacelineConfig, generate_raceline
from f1tenth_rl.track import UNSEEN_MAPS_DIR, Track

BASE = "https://raw.githubusercontent.com/f1tenth/f1tenth_racetracks/main"
DEFAULT = ["Budapest", "Hockenheim", "Monza", "Oschersleben"]


def fetch(src: str) -> str:
    name = src.lower()
    out = UNSEEN_MAPS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    for remote, local in [(f"{src}_map.png", f"{name}.png"), (f"{src}_map.yaml", f"{name}_map.yaml"),
                          (f"{src}_centerline.csv", f"{name}_centerline.csv")]:
        with urllib.request.urlopen(f"{BASE}/{src}/{remote}", timeout=60) as r, open(out / local, "wb") as f:
            shutil.copyfileobj(r, f)
    meta_path = out / f"{name}_map.yaml"
    meta = yaml.safe_load(meta_path.read_text())
    meta["image"] = f"{name}.png"
    meta_path.write_text(yaml.safe_dump(meta))
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", nargs="*", default=DEFAULT, help="f1tenth_racetracks folder names")
    args = p.parse_args()
    cfg = RacelineConfig()
    for src in args.tracks:
        name = fetch(src)
        track = Track(name, UNSEEN_MAPS_DIR)
        rl = generate_raceline(track, cfg)
        rl.to_csv(track.raceline_path)
        print(f"{name:<14} centerline {track.length:6.1f} m  raceline {rl.length:6.1f} m  planned lap {rl.lap_time():6.2f} s")


if __name__ == "__main__":
    main()
