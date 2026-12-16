"""Launch f1tenth_gym_ros on one of this repository's tracks, with our RViz view.

    ros2 launch ros/sim_launch.py map:=ros/out/maps/gbr sx:=0.18 sy:=0.13 stheta:=0.0 rviz:=ros/out/gbr_overview.rviz

Same nodes as f1tenth_gym_ros's gym_bridge_launch.py (bridge, nav2 map server, robot
state publisher, RViz), but the map, start pose and RViz config come from arguments
instead of the package's sim.yaml, and keyboard teleop is off.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("f1tenth_gym_ros")
    cfg = os.path.join(share, "config", "sim.yaml")
    args = {k: LaunchConfiguration(k) for k in ("map", "sx", "sy", "stheta", "rviz")}
    bridge = Node(
        package="f1tenth_gym_ros", executable="gym_bridge", name="bridge",
        parameters=[cfg, {"map_path": args["map"], "map_img_ext": ".png", "num_agent": 1, "kb_teleop": False,
                          "sx": PythonExpression([args["sx"]]), "sy": PythonExpression([args["sy"]]),
                          "stheta": PythonExpression([args["stheta"]])}],
    )
    map_server = Node(
        package="nav2_map_server", executable="map_server",
        parameters=[{"yaml_filename": PythonExpression(["'", args["map"], ".yaml'"])}, {"topic": "map"},
                    {"frame_id": "map"}, {"use_sim_time": True}],
    )
    lifecycle = Node(
        package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_localization",
        parameters=[{"use_sim_time": True}, {"autostart": True}, {"node_names": ["map_server"]}],
    )
    robot = Node(
        package="robot_state_publisher", executable="robot_state_publisher", name="ego_robot_state_publisher",
        # f1tenth_gym_ros dev-humble: mesh racecar URDF; ParameterValue(str) stops launch yaml-parsing it
        parameters=[{"robot_description": ParameterValue(Command([
            "xacro ", os.path.join(share, "urdf", "racecar_mesh.xacro"), " car_name:=ego_racecar",
            ' accent_color:="0.3 0.57 1.0 1.0"', " vehicle:=f1tenth"]), value_type=str)}],
        remappings=[("/robot_description", "ego_robot_description")],
    )
    rviz = Node(package="rviz2", executable="rviz2", name="rviz", arguments=["-d", args["rviz"]])
    return LaunchDescription(
        [DeclareLaunchArgument("map"), DeclareLaunchArgument("sx", default_value="0.0"),
         DeclareLaunchArgument("sy", default_value="0.0"), DeclareLaunchArgument("stheta", default_value="0.0"),
         DeclareLaunchArgument("rviz", default_value=os.path.join(share, "launch", "gym_bridge.rviz")),
         bridge, map_server, lifecycle, robot, rviz]
    )
