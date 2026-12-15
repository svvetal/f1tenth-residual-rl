"""Generate minimum-curvature racelines for every map (or the ones given).

    python scripts/generate_racelines.py            # all maps
    python scripts/generate_racelines.py aut gbr --mu 0.8
"""

import argparse
import dataclasses

from f1tenth_rl.raceline import RacelineConfig, centerline_reference, generate_raceline
from f1tenth_rl.track import Track, available_tracks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", nargs="*", help="map names (default: all in maps/)")
    for f in dataclasses.fields(RacelineConfig):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = p.parse_args()
    cfg = RacelineConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(RacelineConfig)})

    print(f"{'track':<8}{'centerline m':>14}{'raceline m':>12}{'planned lap s':>15}{'centerline lap s':>18}")
    for name in args.tracks or available_tracks():
        track = Track(name)
        rl = generate_raceline(track, cfg)
        rl.to_csv(track.raceline_path)
        cl = centerline_reference(track, cfg)
        print(f"{name:<8}{track.length:>14.1f}{rl.length:>12.1f}{rl.lap_time():>15.2f}{cl.lap_time():>18.2f}")


if __name__ == "__main__":
    main()
