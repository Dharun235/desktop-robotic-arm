"""Launch the MuJoCo tabletop arm node.

    ros2 launch desktop_arm_ros sim.launch.py realtime:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """One sim node; `realtime` passes through as a parameter."""
    realtime = DeclareLaunchArgument("realtime", default_value="true")
    return LaunchDescription([
        realtime,
        Node(package="desktop_arm_ros", executable="sim_node", output="screen",
             parameters=[{
                 "realtime": ParameterValue(LaunchConfiguration("realtime"), value_type=bool),
             }]),
    ])
