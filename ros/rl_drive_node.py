"""ROS 2 node: drive the f1tenth_gym_ros simulator with a Pure Pursuit or trained policy.

Run it with the repository's Python (it needs torch / stable-baselines3) after sourcing ROS 2:

    source /opt/ros/humble/setup.bash
    .venv/bin/python ros/rl_drive_node.py --ros-args -p track:=gbr \
        -p controller:=results/models/sac_residual_s1 -p laps:=2 -p log:=results/ros/gbr_sac.csv

``controller`` is ``pp`` (Stage 1 Pure Pursuit), ``pp_tuned`` or a run directory under
``results/models``; ``filter:=true`` wraps it in the predictive safety filter.

Interface (f1tenth_gym_ros defaults): subscribes ``/scan`` (LaserScan) and
``/ego_racecar/odom`` (Odometry), publishes ``/drive`` (AckermannDriveStamped) at
``rate`` Hz and ``/initialpose`` to place the car. The bridge runs its own physics in
wall-clock time, so control timing jitter is part of the test.

State reconstruction: pose, speed and yaw rate come from odometry. The bridge's gym
does not publish the slip angle or the actual steering angle, so slip comes from the
odometry velocity direction (0 when not published) and steering from the last command.

The node times laps along the track centerline and resets the car (``/initialpose``)
after a crash or after each run of ``laps`` laps, starting the next run from a new
random point. Results are appended to ``log`` as CSV.
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from f1tenth_rl.controllers import PurePursuit, PurePursuitConfig
from f1tenth_rl.sim import VehicleState
from f1tenth_rl.track import Track

REFS = {"pp": {}, "pp_tuned": {"speed_scale": 2.0, "friction_limit": 1.5}}


def make_controller(spec: str, use_filter: bool):
    if spec in REFS:
        ctrl = PurePursuit(PurePursuitConfig(**REFS[spec]))
        ctrl.name = {"pp": "pure_pursuit", "pp_tuned": "pure_pursuit_tuned"}[spec]
    else:
        from f1tenth_rl.rl import PolicyController

        path = pathlib.Path(spec)
        ctrl = PolicyController.load(path if path.is_absolute() else REPO / path)
    if use_filter:
        from f1tenth_rl.safety import FilteredController

        name = ctrl.name + "+filter"
        ctrl = FilteredController(ctrl)
        ctrl.name = name
    return ctrl


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RLDriveNode(Node):
    def __init__(self):
        super().__init__("rl_drive")
        p = self.declare_parameter
        self.track = Track(p("track", "gbr").value)
        spec = p("controller", "pp").value
        self.ctrl = make_controller(spec, p("filter", False).value)
        self.rate = float(p("rate", 25.0).value)
        self.laps = int(p("laps", 1).value)
        self.runs = int(p("runs", 1).value)
        self.start_s = float(p("start_s", -1.0).value)
        self.settle = float(p("settle_s", 1.0).value)
        log = p("log", "").value
        self.log_path = pathlib.Path(log) if log else None
        self.rng = np.random.default_rng(int(p("seed", 0).value))

        self.scan: np.ndarray | None = None
        self.odom: Odometry | None = None
        self.last_steer = 0.0
        self.run_idx = 0
        self.phase = "settle"
        self.phase_t = time.monotonic()
        self._hint = None

        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, "/raceline", latched)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.create_subscription(Odometry, "/ego_racecar/odom", self._odom_cb, 10)
        self.create_timer(1.0 / self.rate, self._tick)

        self._publish_raceline()
        self._place_car()
        self.get_logger().info(f"{self.ctrl.name} on {self.track.name}: {self.runs} run(s) x {self.laps} lap(s)")

    # ----------------------------------------------------------------- inputs
    def _scan_cb(self, msg: LaserScan):
        self.scan = np.asarray(msg.ranges, dtype=np.float32)

    def _odom_cb(self, msg: Odometry):
        self.odom = msg

    def _state(self) -> VehicleState:
        o = self.odom
        vx, vy = o.twist.twist.linear.x, o.twist.twist.linear.y
        beta = math.atan2(vy, vx) if abs(vx) > 0.5 else 0.0
        return VehicleState(x=o.pose.pose.position.x, y=o.pose.pose.position.y, yaw=yaw_of(o.pose.pose.orientation),
                            v=vx, yaw_rate=o.twist.twist.angular.z, beta=beta, steer=self.last_steer, scan=self.scan)

    # ---------------------------------------------------------------- helpers
    def _publish_raceline(self):
        path = Path()
        path.header.frame_id = "map"
        for x, y in self.track.raceline.xy[::2]:
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)

    def _place_car(self):
        s0 = self.start_s if self.start_s >= 0 else float(self.rng.uniform(0.0, self.track.length))
        if self.run_idx > 0 and self.start_s >= 0:
            s0 = float(self.rng.uniform(0.0, self.track.length))
        x, y, yaw = self.track.start_pose(s0)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(x), float(y)
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pose_pub.publish(msg)
        self._send(0.0, 0.0)
        self.start_s_run = s0
        self.phase, self.phase_t = "settle", time.monotonic()

    def _send(self, steer: float, speed: float):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle, msg.drive.speed = float(steer), float(speed)
        self.drive_pub.publish(msg)
        self.last_steer = float(steer)

    def _in_wall(self, st: VehicleState) -> bool:
        # footprint check against the map, same as RaceSim (half length 0.29 m, half width 0.155 m)
        c, s = math.cos(st.yaw), math.sin(st.yaw)
        corners = np.array([[0.29, 0.155], [0.29, -0.155], [-0.29, 0.155], [-0.29, -0.155]])
        pts = corners @ np.array([[c, s], [-s, c]]) + np.array([st.x, st.y])
        occ = self._occ
        ox, oy = self.track.spec.origin[:2]
        cols = ((pts[:, 0] - ox) / self.track.spec.resolution).astype(int)
        rows = ((pts[:, 1] - oy) / self.track.spec.resolution).astype(int)
        h, w = occ.shape
        if np.any((cols < 0) | (cols >= w) | (rows < 0) | (rows >= h)):
            return True
        return bool(np.any(occ[rows, cols] == 0))

    @property
    def _occ(self):
        if not hasattr(self, "_occ_cache"):
            self._occ_cache = self.track.occupancy_grid()
        return self._occ_cache

    def _log(self, row: dict):
        self.get_logger().info(str(row))
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with open(self.log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # ------------------------------------------------------------------- loop
    def _tick(self):
        if self.scan is None or self.odom is None:
            return
        now = time.monotonic()
        if self.phase == "done":
            self._send(0.0, 0.0)
            return
        if self.phase == "settle":
            self._send(0.0, 0.0)
            if now - self.phase_t >= self.settle:
                st = self._state()
                self._s_prev, _, self._hint = self.track.centerline.project(st.pose)
                self._dist, self._lap_start, self._t0, self._lap = 0.0, now, now, 0
                self._dt = []
                self.ctrl.reset(self.track)
                self.phase = "drive"
            return

        st = self._state()
        s, _, self._hint = self.track.centerline.project(st.pose, self._hint)
        L = self.track.length
        self._dist += (s - self._s_prev + L / 2) % L - L / 2
        self._s_prev = s

        t_ctrl = time.perf_counter()
        steer, speed = self.ctrl.act(st)
        self._dt.append(time.perf_counter() - t_ctrl)
        self._send(steer, speed)

        base = {"track": self.track.name, "controller": self.ctrl.name, "run": self.run_idx,
                "start_s": round(self.start_s_run, 2)}
        if self._in_wall(st):
            self._log(dict(base, lap=self._lap + 1, lap_time=float("nan"), completed=False, collision=True,
                           compute_ms=1e3 * float(np.mean(self._dt))))
            self._next_run()
            return
        if self._dist >= (self._lap + 1) * L * 0.995 and now - self._lap_start > 5.0:
            self._lap += 1
            self._log(dict(base, lap=self._lap, lap_time=round(now - self._lap_start, 3), completed=True,
                           collision=False, compute_ms=1e3 * float(np.mean(self._dt))))
            self._lap_start = now
            if self._lap >= self.laps:
                self._next_run()
        elif now - self._lap_start > 250.0:
            self._log(dict(base, lap=self._lap + 1, lap_time=float("nan"), completed=False, collision=False,
                           compute_ms=1e3 * float(np.mean(self._dt))))
            self._next_run()

    def _next_run(self):
        self.run_idx += 1
        if self.run_idx >= self.runs:
            self.phase = "done"
            self._send(0.0, 0.0)
            self.get_logger().info("all runs finished")
            raise SystemExit
        self._place_car()


def main():
    rclpy.init()
    node = RLDriveNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    node._send(0.0, 0.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
