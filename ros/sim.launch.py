"""Simulated arm under ROS: MuJoCo via ros2_control, MoveIt pick-and-place, Foxglove.

Writes the scene MJCF and robot description first, so a scene change needs no other step.
Open Foxglove at ws://localhost:8765, then type in /command or click a point in 3D.

    ros2 launch /ws/ros/sim.launch.py scene:=animals
"""

import tempfile

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from desktop_arm import robot_description, ros_config, scene

FOXGLOVE_PORT = 8765
# The cameras render in software (llvmpipe: no GPU in the container): at 5 Hz on every core
# they took ~3.5 of 6 CPUs even while idle. At 1 Hz on 2 threads a survey took 29 s instead
# of 53 s (2026-12-07); pictures are only needed while surveying.
CAMERA_RATE = 1.0  # Hz
RENDER_THREADS = "2"


def _nodes(context) -> list:
    """Every process, once the scene argument is known."""
    scene.write_mjcf(scene.load(LaunchConfiguration("scene").perform(context)))
    robot_description.write()
    controllers = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(ros_config.controllers(), controllers)
    controllers.close()
    description = {"robot_description": ros_config.URDF.read_text(), "use_sim_time": True}
    sim_time = {"use_sim_time": True}
    spawners = [Node(package="controller_manager", executable="spawner",
                     arguments=[name, "--param-file", controllers.name], output="both")
                for name in ("joint_state_broadcaster", ros_config.ARM_CONTROLLER,
                             ros_config.GRIPPER_CONTROLLER)]
    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[description], output="both"),
        Node(package="mujoco_ros2_control", executable="ros2_control_node",
             parameters=[sim_time, controllers.name,
                         {"mujoco_plugins.mujoco_camera_plugin.camera_publish_rate": CAMERA_RATE}],
             additional_env={"LP_NUM_THREADS": RENDER_THREADS}, output="both",
             on_exit=Shutdown()),
        *spawners,
        Node(package="foxglove_bridge", executable="foxglove_bridge", output="both",
             parameters=[{**sim_time, "port": FOXGLOVE_PORT, "address": "0.0.0.0",
                          "asset_uri_allowlist": [r"^file:///ws/resources/.*\.stl$"]}]),
        # MoveItPy aborts at start-up in about half the starts ("qos_overrides./clock...
        # could not be set", 1 of 2 on 2026-12-07) when given simulation time: start again.
        ExecuteProcess(cmd=["python3", "-m", "desktop_arm.arm_node"], output="both",
                       respawn=True, respawn_delay=2.0),
    ]


def generate_launch_description() -> LaunchDescription:
    """Launch description with a `scene` argument (name in scenes/ or a .toml path)."""
    return LaunchDescription([
        DeclareLaunchArgument("scene", default_value=str(scene.DEFAULT_SCENE)),
        OpaqueFunction(function=_nodes),
    ])
