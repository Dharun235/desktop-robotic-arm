"""Parameters for the ROS side: ros2_control controllers and MoveIt, as plain dicts.

Joint names come from `scene`, the description from `robot_description`, so nothing is
written twice. Plain dicts keep this importable (and testable) without ROS installed.
"""

from desktop_arm import robot_description, scene

DESCRIPTION = robot_description.OUT
URDF = DESCRIPTION / "so101_paraflex.urdf"
SRDF = DESCRIPTION / "so101_paraflex.srdf"
UPDATE_RATE = 100  # Hz, controller loop; the mujoco_ros2_control demos run at 100
# Not measured on the servos yet: TOTG needs some limit to time the path.
ACCELERATION = 10.0  # rad/s^2
MOVEIT_NODE = "moveit"
ARM_CONTROLLER = "arm_controller"
GRIPPER_CONTROLLER = "gripper_controller"


def controllers() -> dict:
    """ros2_control parameters: joint states, a trajectory controller and the jaw command."""
    return {
        "controller_manager": {"ros__parameters": {"update_rate": UPDATE_RATE}},
        "joint_state_broadcaster": {"ros__parameters": {
            "type": "joint_state_broadcaster/JointStateBroadcaster"}},
        ARM_CONTROLLER: {"ros__parameters": {
            "type": "joint_trajectory_controller/JointTrajectoryController",
            "joints": list(scene.ARM_JOINTS),
            "command_interfaces": ["position"],
            "state_interfaces": ["position", "velocity"]}},
        # Jaw slide position in metres (`paraflex.jaw_position`) on /gripper_controller/commands.
        GRIPPER_CONTROLLER: {"ros__parameters": {
            "type": "forward_command_controller/ForwardCommandController",
            "joints": [scene.JAW_JOINTS[0]],
            "interface_name": "position"}},
    }


def moveit() -> dict:
    """MoveItPy parameters: description, pick_ik, OMPL RRTConnect, execution via `arm_controller`.

    Raises FileNotFoundError before `python -m desktop_arm.robot_description` has run.
    """
    if not URDF.exists():
        raise FileNotFoundError(f"{URDF} missing; run `python -m desktop_arm.robot_description`")
    return {
        "robot_description": URDF.read_text(),
        "robot_description_semantic": SRDF.read_text(),
        # Five joints cannot hold every orientation: pick_ik trades rotation for position.
        "robot_description_kinematics": {"arm": {
            "kinematics_solver": "pick_ik/PickIkPlugin", "kinematics_solver_timeout": 0.05,
            "mode": "global", "position_scale": 1.0, "rotation_scale": 0.5,
            "position_threshold": 0.001, "orientation_threshold": 0.05}},
        "robot_description_planning": {"joint_limits": {
            name: {"has_acceleration_limits": True, "max_acceleration": ACCELERATION}
            for name in scene.ARM_JOINTS}},
        "planning_pipelines": {"pipeline_names": ["ompl"]},
        "ompl": {
            "planning_plugins": ["ompl_interface/OMPLPlanner"],
            "request_adapters": ["default_planning_request_adapters/ResolveConstraintFrames",
                                 "default_planning_request_adapters/ValidateWorkspaceBounds",
                                 "default_planning_request_adapters/CheckStartStateBounds",
                                 "default_planning_request_adapters/CheckStartStateCollision"],
            "response_adapters": [
                "default_planning_response_adapters/AddTimeOptimalParameterization",
                "default_planning_response_adapters/ValidateSolution"],
            "planner_configs": {"RRTConnect": {"type": "geometric::RRTConnect", "range": 0.0}},
            "arm": {"planner_configs": ["RRTConnect"]}},
        "plan_request_params": {"planning_attempts": 1, "planning_pipeline": "ompl",
                                "planner_id": "RRTConnect", "planning_time": 2.0,
                                "max_velocity_scaling_factor": 1.0,
                                "max_acceleration_scaling_factor": 1.0},
        "moveit_controller_manager":
            "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": {
            "controller_names": [ARM_CONTROLLER],
            ARM_CONTROLLER: {"type": "FollowJointTrajectory",
                             "action_ns": "follow_joint_trajectory", "default": True,
                             "joints": list(scene.ARM_JOINTS)}},
    }


def moveit_params() -> dict:
    """MoveItPy's parameter file: `moveit()` for its node, simulation time for every node.

    MoveIt makes more nodes than the one named (moveit_simple_controller_manager among them)
    and switches them to simulation time after they start; rclcpp then subscribes to /clock
    from a callback and aborts ("qos_overrides./clock.subscription.durability could not be
    set", moveit/moveit2#2940): 5 of 5 starts on 2026-12-08. Given from the start, the
    switch is no change.
    """
    return {MOVEIT_NODE: {"ros__parameters": moveit()},
            "/**": {"ros__parameters": {"use_sim_time": True}}}
