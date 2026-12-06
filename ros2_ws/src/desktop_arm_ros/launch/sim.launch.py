"""Launch the MuJoCo tabletop arm node.

    ros2 launch desktop_arm_ros sim.launch.py realtime:=false llm:=qwen2.5:1.5b
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """One sim node; `realtime` and `llm` pass through as parameters."""
    realtime = DeclareLaunchArgument("realtime", default_value="true")
    llm = DeclareLaunchArgument("llm", default_value="")
    return LaunchDescription([
        realtime,
        llm,
        Node(package="desktop_arm_ros", executable="sim_node", output="screen",
             parameters=[{
                 "realtime": ParameterValue(LaunchConfiguration("realtime"), value_type=bool),
                 "llm": ParameterValue(LaunchConfiguration("llm"), value_type=str),
             }]),
    ])
