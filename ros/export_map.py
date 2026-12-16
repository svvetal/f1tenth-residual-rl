"""Export a repository track in the layout f1tenth_gym_ros expects.

    python ros/export_map.py gbr ros/out/maps     # -> ros/out/maps/gbr.yaml + gbr.png

The bridge loads ``<map_path>.yaml`` and ``<map_path><map_img_ext>``, and the nav2 map
server reads the ``image`` field of the same YAML, so both files must share a stem.
Also prints a start pose on the centerline (``sx sy stheta``) for the bridge config.
"""

import pathlib
import shutil
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from f1tenth_rl.track import Track


def main():
    name, out = sys.argv[1], pathlib.Path(sys.argv[2])
    track = Track(name)
    out.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((track.dir / f"{name}_map.yaml").read_text())
    shutil.copy(track.spec.image, out / f"{name}.png")
    meta["image"] = f"{name}.png"
    (out / f"{name}.yaml").write_text(yaml.safe_dump(meta))
    x, y, yaw = track.start_pose(0.0)
    print(f"{out / name} {x:.4f} {y:.4f} {yaw:.4f}")


if __name__ == "__main__":
    main()
