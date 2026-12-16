"""Write an RViz 2 config for recording a track: map, LiDAR, car model and raceline.

    python ros/make_rviz.py gbr overview ros/out/gbr_overview.rviz   # whole track, top-down
    python ros/make_rviz.py gbr chase    ros/out/gbr_chase.rviz      # camera follows the car

Display settings follow f1tenth_gym_ros's gym_bridge.rviz (MIT licence, H. Zheng);
docks are hidden so the recording shows only the 3D view.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from f1tenth_rl.track import Track

TEMPLATE = """Panels: []
Visualization Manager:
  Class: ""
  Displays:
    - Alpha: 1
      Class: rviz_default_plugins/Map
      Color Scheme: map
      Draw Behind: true
      Enabled: true
      Name: Map
      Topic:
        Depth: 5
        Durability Policy: Transient Local
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /map
      Use Timestamp: false
      Value: true
    - Alpha: 1
      Buffer Length: 1
      Class: rviz_default_plugins/Path
      Color: 255; 46; 126
      Enabled: true
      Head Diameter: 0.3
      Head Length: 0.2
      Length: 0.3
      Line Style: Billboards
      Line Width: {path_width}
      Name: Raceline
      Offset:
        X: 0
        Y: 0
        Z: 0
      Pose Style: None
      Radius: 0.03
      Shaft Diameter: 0.1
      Shaft Length: 0.1
      Topic:
        Depth: 1
        Durability Policy: Transient Local
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /raceline
      Value: true
    - Alpha: 1
      Autocompute Intensity Bounds: true
      Class: rviz_default_plugins/LaserScan
      Color: 0; 220; 255
      Color Transformer: FlatColor
      Decay Time: 0
      Enabled: true
      Name: LaserScan
      Position Transformer: XYZ
      Selectable: false
      Size (Pixels): 3
      Size (m): {scan_size}
      Style: Points
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Best Effort
        Value: /scan
      Use Fixed Frame: true
      Use rainbow: false
      Value: true
    - Angle Tolerance: 0
      Class: rviz_default_plugins/Odometry
      Covariance:
        Orientation:
          Value: false
        Position:
          Value: false
        Value: false
      Enabled: {show_arrow}
      Keep: 1
      Name: CarArrow
      Position Tolerance: 0
      Shape:
        Alpha: 1
        Axes Length: 1
        Axes Radius: 0.1
        Color: 255; 200; 0
        Head Length: {head_len}
        Head Radius: {head_rad}
        Shaft Length: {shaft_len}
        Shaft Radius: {shaft_rad}
        Value: Arrow
      Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Best Effort
        Value: /ego_racecar/odom
      Value: {show_arrow}
    - Alpha: 1
      Class: rviz_default_plugins/RobotModel
      Collision Enabled: false
      Description File: ""
      Description Source: Topic
      Description Topic:
        Depth: 5
        Durability Policy: Volatile
        History Policy: Keep Last
        Reliability Policy: Reliable
        Value: /ego_robot_description
      Enabled: true
      Name: RobotModel
      TF Prefix: ""
      Update Interval: 0
      Value: true
      Visual Enabled: true
  Enabled: true
  Global Options:
    Background Color: 20; 24; 28
    Fixed Frame: map
    Frame Rate: 30
  Name: root
  Tools:
    - Class: rviz_default_plugins/MoveCamera
  Transformation:
    Current:
      Class: rviz_default_plugins/TF
  Value: true
  Views:
    Current:
{view}
    Saved: ~
Window Geometry:
  Displays:
    collapsed: true
  Height: {height}
  Hide Left Dock: true
  Hide Right Dock: true
  Width: {width}
  X: 0
  Y: 0
"""

OVERVIEW = """      Angle: {angle}
      Class: rviz_default_plugins/TopDownOrtho
      Enable Stereo Rendering:
        Value: false
      Invert Z Axis: false
      Name: Current View
      Near Clip Distance: 0.01
      Scale: {scale}
      Target Frame: <Fixed Frame>
      Value: TopDownOrtho (rviz_default_plugins)
      X: {x}
      Y: {y}"""

CHASE = """      Class: rviz_default_plugins/ThirdPersonFollower
      Distance: 5
      Enable Stereo Rendering:
        Value: false
      Focal Point:
        X: -0.6
        Y: 0
        Z: 0
      Focal Shape Fixed Size: true
      Focal Shape Size: 0.05
      Invert Z Axis: false
      Name: Current View
      Near Clip Distance: 0.01
      Pitch: 0.42
      Target Frame: ego_racecar/base_link
      Value: ThirdPersonFollower (rviz_default_plugins)
      Yaw: 3.14159"""


def main():
    name, view, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
    win_w, win_h = 1600, 840  # RViz window on the 1600x900 virtual screen
    width, height = 1550, 730  # its 3D view (record.sh crops the video to this area)
    track = Track(name)
    xy = track.raceline.xy
    lo, hi = xy.min(0) - 2.0, xy.max(0) + 2.0
    span = hi - lo
    # rotate tall tracks by 90 degrees so they fill a landscape frame
    angle = 1.5708 if span[1] > span[0] * 1.2 else 0.0
    w, h = (span[1], span[0]) if angle else (span[0], span[1])
    scale = float(min((width - 40) / w, (height - 40) / h))
    if view == "overview":
        v = OVERVIEW.format(angle=angle, scale=round(scale, 3), x=round(float(np.mean([lo[0], hi[0]])), 3),
                            y=round(float(np.mean([lo[1], hi[1]])), 3))
        path_width, scan_size = max(0.06, 2.5 / scale), max(0.05, 2.5 / scale)
        # the car is ~6 px long at this zoom, so mark it with a big arrow (about 60 px)
        arrow = {"show_arrow": "true", "shaft_len": round(40 / scale, 2), "shaft_rad": round(6 / scale, 2),
                     "head_len": round(20 / scale, 2), "head_rad": round(13 / scale, 2)}
    else:
        v = CHASE
        path_width, scan_size = 0.06, 0.05
        arrow = {"show_arrow": "false", "shaft_len": 1, "shaft_rad": 0.05, "head_len": 0.3, "head_rad": 0.1}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.format(view=v, width=win_w, height=win_h, path_width=round(path_width, 3),
                                   scan_size=round(scan_size, 3), **arrow))
    print(out)


if __name__ == "__main__":
    main()
