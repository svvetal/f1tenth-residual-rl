# ROS 2 deployment results (f1tenth_gym_ros, Humble)

Policies run unchanged in the official F1TENTH ROS 2 simulator
([f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros), `dev-humble`) through
`ros/rl_drive_node.py` (`/scan` + `/ego_racecar/odom` in, `/drive` out, 25 Hz). Videos are RViz
recordings made on a hidden Xvfb display by `ros/record.sh`; the yellow arrow marks the car.

- `ros_vs_python.md`: lap times in ROS vs this repo's Python sim from the same starts (agree within 0.16 s,
  except the safety-filtered run, +0.7 s: the filter's ~8 ms per step runs inside the real-time loop).
- `laps.csv`: every ROS lap.
- `videos/`: one lap each from a standing start on GBR (Pure Pursuit, tuned Pure Pursuit, SAC residual, SAC residual
  on the tuned base with the safety filter, distilled GRU student), a chase-camera lap of the SAC residual, SAC residual
  on AUT, ESP and MCO, and `gbr_pp_vs_sac.mp4` (Pure Pursuit vs SAC residual side by side).
