# ROS 2 (Jazzy) manipulation stack for an SO-100 / SO-101 desktop arm: MoveIt 2, ros2_control, behavior trees, and whether Nav2 applies

Research date: 2026-12-05. Repo activity ("pushed") dates were read from the GitHub API on that day. A pushed date shows recent activity on some branch. It does not prove the Jazzy branch is maintained.

Kinematics fact behind most of these notes: the SO-100/SO-101 has 6 Feetech STS3215 servos, but only **5 move the arm**. The 6th drives the gripper. The arm can control end-effector position (3) and two orientation axes. It cannot freely set roll about the tool axis — [openEuler 5DOF kinematic constraints page](https://pages.openeuler.openatom.cn/embedded/docs/build/html/master/features/embodied_ai/motion_planning/dof_kinematic_constraints.html); [ROS Answers: 5 DOF and MoveIt IK](https://answers.ros.org/question/304964/solved-5-dof-and-moveit-ik). The task describes it as "6-DoF", but for IK it is a 5-DoF arm.

## Q1. Nav2: what it is, whether any of it helps an arm, and what the arm equivalent is

### Takeaway
Nav2 is the wrong tool for arm motion. It is a navigation framework for mobile robots: costmaps, path planners and controllers for a base moving in 2D. The arm equivalent is MoveIt 2 together with ros2_control. Nav2 does use reusable ideas (BehaviorTree.CPP trees, lifecycle-managed servers, pluginlib plugins), and those can be borrowed at the orchestration layer, but none of its planners, controllers or costmaps apply.

### Cited Findings
- Nav2 calls itself a production-grade navigation framework that succeeds the ROS Navigation Stack, "designed to let mobile robots complete user-defined tasks." Its parts are the BT Navigator, the Planner Server and Controller Server (swappable plugins), Costmap 2D, and the Lifecycle Manager. Newer releases add a Docking Server and a Following Server. The overview does not mention manipulators — [Nav2 docs (rolling)](https://docs.nav2.org/rolling/)
- `nav2_behavior_tree` supplies a C++ template class for wrapping ROS 2 actions and services as BT nodes, plus a generic engine class for running trees inside ROS 2 nodes. It depends on `rclcpp_lifecycle` — [nav2_behavior_tree package (index.ros.org)](https://index.ros.org/p/nav2_behavior_tree); [nav2_behavior_tree Kilted API](https://docs.ros.org/en/kilted/p/nav2_behavior_tree/__standards.html)
- It has been reused outside navigation before. The Aerostack2 drone stack borrowed the service/action BT node implementation from nav2_behavior_tree — [as2_behavior_tree](https://docs.ros.org/en/humble/p/as2_behavior_tree/index.html)
- The BehaviorTree.CPP site lists both Nav2 and MoveIt as users — [behaviortree.dev](https://www.behaviortree.dev/)

### Inferences
- Nav2 → arm mapping: Planner Server becomes the MoveIt planning pipeline (OMPL/Pilz/STOMP/CHOMP). Controller Server becomes ros2_control's `joint_trajectory_controller`, or MoveIt Servo for real-time control. Costmap 2D becomes the MoveIt PlanningScene with an Octomap built from depth data. BT Navigator becomes MTC, called from a BehaviorTree.CPP tree.
- Use BehaviorTree.CPP plus BehaviorTree.ROS2 directly rather than depending on Nav2 packages. Installing Nav2 to borrow `BtActionNode` adds a lot of unused dependencies.
- Nav2 only becomes relevant if the arm is later mounted on a mobile base (for example the LeKiwi base). Nav2 would then move the base while MoveIt moves the arm.

### Gaps
- I found no documented example of Nav2 lifecycle nodes or the BT Navigator driving a manipulator.

## Q2. MoveIt 2: planners, Servo, MTC, grasping, perception, IK, and 5-DoF handling

### Takeaway
MoveIt 2 is the right core for "grasp at X, place at Y." OMPL handles general planning and Pilz handles straight-line approach and retreat moves. MTC chains the pick and place stages, and the PlanningScene with Octomap provides collision checking from camera data. The weak point is IK. Because the SO-101 has 5 arm DoF, full 6-D pose goals routinely fail. Use position-only IK (KDL `position_only_ik`, or pick_ik with `rotation_scale: 0`), an analytic IKFast plugin, or grasp poses generated to respect the missing roll axis. pick_ik is now deprecated by PickNik and bio_ik has been dormant since early 2025.

### Cited Findings
**Planners**
- The `moveit_planners` directory on MoveIt 2 `main` contains `ompl`, `pilz_industrial_motion_planner`, `stomp` and `chomp`. The docs also have a TrajOpt planner tutorial — [moveit2 repo, moveit_planners](https://github.com/moveit/moveit2/tree/main/moveit_planners); [MoveIt examples index](https://moveit.picknik.ai/main/doc/examples/examples.html)
- MoveIt 2 ships binaries for Jazzy and Rolling on Ubuntu 24.04. Recent tags are 2.15.x, plus `kilted-2.14.3`. A `jazzy` branch exists. Last push was 2026-12-02 — [MoveIt binary install](https://moveit.ros.org/install-moveit2/binary); [moveit/moveit2](https://github.com/moveit/moveit2)

**MoveIt Servo (real-time control)**
- Servo accepts three input types: joint jog (`JointJog`), end-effector twist (`TwistStamped`) and pose (`PoseStamped`). It enforces joint position and velocity limits. It slows motion near collisions (status `HALT_FOR_COLLISION`) and near singularities. It publishes `trajectory_msgs/JointTrajectory` or `std_msgs/Float64MultiArray`, which feed a ros2_control trajectory controller or a forward/position controller. Optional smoothing plugins are Butterworth, AccelerationLimited and Ruckig. A real-time kernel is recommended for hardware — [MoveIt Realtime Servo tutorial](https://moveit.picknik.ai/main/doc/examples/realtime_servo/realtime_servo_tutorial.html)
- The Servo page does not cover reduced-DoF arms — [same](https://moveit.picknik.ai/main/doc/examples/realtime_servo/realtime_servo_tutorial.html)

**MoveIt Task Constructor (MTC)**
- MTC splits a task into stages that pass `InterfaceState`s between them. Stage kinds: Generators (e.g. `CurrentState`, `GeneratePose`/`GenerateGraspPose`), Propagators (e.g. `MoveRelative` for approach and retreat), Connectors (`Connect`, which plans between stages), and Wrappers (e.g. `ComputeIK`, which turns Cartesian poses into joint configurations). It has Serial and Parallel containers. Built-in solvers are `PipelinePlanner`, `JointInterpolation` and `CartesianPath` — [MTC concepts](https://moveit.picknik.ai/main/doc/concepts/moveit_task_constructor/moveit_task_constructor.html)
- The repo is active, last pushed 2026-11-23 — [moveit/moveit_task_constructor](https://github.com/moveit/moveit_task_constructor)

**Grasp generation**
- The MoveIt docs carry "MoveIt Grasps" and "MoveIt Deep Grasps" tutorials, and MTC has a `GenerateGraspPose` stage — [MoveIt examples index](https://moveit.picknik.ai/main/doc/examples/examples.html); [MTC concepts](https://moveit.picknik.ai/main/doc/concepts/moveit_task_constructor/moveit_task_constructor.html)

**Collision checking from camera data**
- The occupancy map monitor builds an Octomap through two updater plugins: PointCloud (`sensor_msgs/PointCloud2`) and DepthImage. Parameters include `octomap_resolution`, `max_range`, `point_subsample` and `max_update_rate`. Self-filtering uses `padding_offset`/`padding_scale` and publishes `filtered_cloud_topic`. TF must give the camera-to-world transform. No GPU is required — [MoveIt Perception Pipeline tutorial](https://moveit.picknik.ai/main/doc/examples/perception_pipeline/perception_pipeline_tutorial.html)

**IK plugins**
- MoveIt 2 core ships these kinematics plugins: `kdl_kinematics_plugin`, `cached_ik_kinematics_plugin`, `ikfast_kinematics_plugin` and `srv_kinematics_plugin` — [moveit2 repo, moveit_kinematics](https://github.com/moveit/moveit2/tree/main/moveit_kinematics)
- KDL is the default solver (numerical, serial chains only, obeys URDF limits). The `position_only_ik: True` setting **works only with KDL**. The LMA solver and Cached IK (including CachedTRAC when TRAC-IK is present) are also documented — [MoveIt kinematics configuration](https://moveit.picknik.ai/main/doc/examples/kinematics_configuration/kinematics_configuration_tutorial.html)
- pick_ik parameters: `mode` local or global (global adds an evolutionary search), `position_scale`, `rotation_scale` (0.0 means position-only, and the orientation threshold is then ignored), `position_threshold` (0.001 = 1 mm), `orientation_threshold`, `minimal_displacement_weight` (small nonzero values suit servoing), approximate-solution thresholds, and custom cost functions — [MoveIt pick_ik tutorial](https://moveit.picknik.ai/main/doc/how_to_guides/pick_ik/pick_ik_tutorial.html)
- **pick_ik is deprecated.** The README says: "pick_ik is deprecated by PickNik. Its performance did not meet our requirements..." PickNik offers only basic maintenance and is looking for a community owner. Last push was 2026-09-19 — [PickNikRobotics/pick_ik README](https://github.com/PickNikRobotics/pick_ik)
- bio_ik (TAMS) is a MoveIt plugin based on particle optimization and a genetic algorithm. Its last push was 2025-02-04, with only `master` and `docs` branches. I saw no ROS 2 Jazzy-specific branch — [TAMS-Group/bio_ik](https://github.com/TAMS-Group/bio_ik)
- Some arm configurations cannot reach a given orientation at all. With 3-DoF position fixed, a 5-DoF arm cannot achieve arbitrary orientations — [ROS Answers](https://answers.ros.org/question/304964/solved-5-dof-and-moveit-ik); TRAC-IK has a reported issue failing on a 5-DoF chain — [trac_ik issue #6](https://bitbucket.org/traclabs/trac_ik/issues/6/trac_ik-plugin-fails-to-find-a-solution)
- An SO-101-specific doc (openEuler embodied-AI) recommends `position_only_ik: True` with `kinematics_solver_attempts: 50`. In that mode orientation becomes a hint rather than a constraint. This is a secondary source — [openEuler 5DOF constraints](https://pages.openeuler.openatom.cn/embedded/docs/build/html/master/features/embodied_ai/motion_planning/dof_kinematic_constraints.html)
- brukg/SO-100-arm ships a `so_arm_100_5dof_arm_ikfast_plugin` (v0.1.0), an analytic IKFast solver for the 5-DoF chain — [index.ros.org so_arm_100](https://index.ros.org/r/so_arm_100/)

### Inferences
- Recommended IK setup for the SO-101:
  1. First choice is KDL with `position_only_ik: true`. It is simple and in core. The trade-off is that orientation is not controlled.
  2. pick_ik with `rotation_scale` around 0.0–0.2 lets orientation be a soft objective. It still works on Jazzy, but it is deprecated, so avoid locking into it.
  3. An IKFast `TranslationDirection5D`-style analytic solver (as in brukg's plugin) gives deterministic 5-DoF solutions: position plus approach direction, which suits top-down grasps.
- Grasp generation must output poses the 5-DoF arm can reach. In practice that means approach direction plus position, with the tool roll determined by the arm's base yaw. A generic 6-DoF grasp sampler (GPD or Deep Grasps) will produce many unreachable candidates. A simple custom MTC generator, such as top-down grasps with yaw = atan2(y, x), is more practical.
- Pilz `LIN` motions for approach and retreat, combined with 5-DoF IK, may fail on orientation constraints. Use MTC `MoveRelative` with the CartesianPath solver and position-only tolerances.
- STOMP and CHOMP are optional. OMPL (RRTConnect) plus time parameterization is enough for a desktop arm.

### Gaps
- I found no SO-101 benchmark comparing IK success rates across KDL, pick_ik, bio_ik and IKFast.
- I did not fetch a working Jazzy guide for MoveIt Grasps or Deep Grasps, and their maintenance status is unverified.
- I did not verify TRAC-IK's Jazzy release status from a primary source.

## Q3. Existing SO-100/SO-101 ROS 2 packages, Feetech ros2_control drivers, and MuJoCo integration

### Takeaway
Several usable building blocks exist. legalaspro/so101-ros-physical-ai (Jazzy) is the most complete SO-101 stack: Feetech ros2_control driver, MoveIt 2 config, teleop, and LeRobot dataset and policy bridges. brukg/SO-100-arm has a Jazzy apt hardware package and a 5-DoF IKFast plugin. ros-controls/mujoco_ros2_control is officially released for Jazzy and actively maintained. No single repo combines SO-101, MoveIt, MuJoCo and MTC pick-and-place out of the box.

### Cited Findings
**SO-101 / SO-100 stacks**
- **legalaspro/so101-ros-physical-ai**: ROS 2 Jazzy. Includes a Feetech STS3215 ros2_control driver (`feetech_ros2_driver` as a submodule), `so101_moveit_config` (SRDF, OMPL, **KDL** kinematics), `so101_description` (URDF/Xacro), teleop, an episode recorder, rosbag→LeRobot v3.0 conversion, and policy inference (ACT/SmolVLA on device, or any LeRobot policy via a remote GPU `policy_server`). It requires LeRobot motor setup and calibration first. 140 stars, last push 2026-05-10 — [GitHub README](https://github.com/legalaspro/so101-ros-physical-ai); [ROS Discourse announcement, 2026-03-09](https://discourse.openrobotics.org/t/end-to-end-imitation-learning-for-so-101-with-ros-2/53046)
- **brukg/SO-100-arm** (index name `so_arm_100`) contains packages `so_arm_100_description`, `_bringup`, `_moveit_config` and `_5dof_arm_ikfast_plugin`. The separate `so_arm_100_hardware` package installs on Jazzy with `apt install ros-jazzy-so-arm-100-hardware`. It targets Feetech SMS/STS servos and needs calibration with `calibrate_arm.py`. MoveIt2 support is marked "In Progress" (Gazebo and motion-planning tests pending). 141 stars, last push 2026-08-05 — [index.ros.org so_arm_100](https://index.ros.org/r/so_arm_100/); [GitHub](https://github.com/brukg/SO-100-arm)
- **nimiCurtis/so101_ros2** is a LeRobot↔ROS 2 bridge that runs LeRobot's Python inside a conda env. Its focus is teleop and dataset recording, with Isaac Sim integration. The README states "MoveIt motion planning and Gazebo simulation support are a work in progress." Its examples use Humble and Python 3.10. 56 stars, last push 2025-12-13, so roughly a year stale — [GitHub](https://github.com/nimiCurtis/so101_ros2); [docs](https://so101-ros2.readthedocs.io)
- **iltlo/feetech_arm_control** provides a ROS 2 hardware interface, URDF and MoveIt 2 config for a 6-DoF STS3215 arm (a Simple Automation design, **not** the SO-101). 98 stars, last push 2026-11-29 — [GitHub](https://github.com/iltlo/feetech_arm_control)
- openEuler IB_Robot has a `so101_hardware` C++ ros2_control plugin that uses the FTServo SDK, with moveit, moveit_servo and gz_ros2_control dependencies — [gitcode IB_Robot](https://gitcode.com/openeuler/IB_Robot/tree/master/src/so101_hardware)
- The upstream hardware repo TheRobotStudio/SO-ARM100 is very active (8.3k stars, last push 2026-11-20) — [GitHub](https://github.com/TheRobotStudio/SO-ARM100)

**Feetech ros2_control drivers**
- **feetech_ros2_driver** is a ros2_control hardware interface for Feetech servos. Maintainer Jafar Uruc; BSD license. v0.2.2 was released 2026-01-21 and is listed for humble, jazzy, kilted, lyrical and rolling. The repo is now at ros-physical-ai/feetech_ros2_driver (upstream JafarAbdi), with last push 2026-09-21 and 48 stars. The index page does not list supported servo models — [index.ros.org](https://index.ros.org/p/feetech_ros2_driver); [GitHub](https://github.com/ros-physical-ai/feetech_ros2_driver). legalaspro's stack uses it with STS3215 servos, which is indirect evidence that it works with STS3215 — [legalaspro README](https://github.com/legalaspro/so101-ros-physical-ai)
- **adityakamath/sts_hardware_interface** is a ros2_control System interface for Feetech STS-series servos (STS3215) with position and velocity modes. 21 stars, last push 2026-12-01 — [GitHub](https://github.com/adityakamath/sts_hardware_interface); [DeepWiki](https://deepwiki.com/adityakamath/sts_hardware_interface)

**MuJoCo ↔ ros2_control**
- **ros-controls/mujoco_ros2_control** is released for Jazzy (`ros-jazzy-mujoco-ros2-control`, plus a demos package). It has moved from NASA iMETRO to the ros-controls org for community maintenance. It includes sensor plugins (RGB-D cameras, lidar). It requires its own modified ros2_control node, because the upstream `ros2_control_node` is incompatible. One README notes testing on Jazzy with MuJoCo 3.4.0 — [control.ros.org Jazzy docs](https://control.ros.org/jazzy/doc/mujoco_ros2_control/doc/index.html); [Discourse announcement](https://discourse.openrobotics.org/t/introducing-mujoco-ros2-control-high-fidelity-simulation-for-ros-2/52683)
- Repo activity: 284 stars, last push 2026-12-01 — [GitHub](https://github.com/ros-controls/mujoco_ros2_control)
- A different DFKI project, also called "MujocoROS2Control", lists Jazzy as unstable. Do not confuse the two — [science.ecosyste.ms](https://science.ecosyste.ms/projects/799884)

### Inferences
- Suggested assembly:
  1. URDF and MoveIt config from legalaspro (SO-101, Jazzy, KDL), switched to `position_only_ik` or IKFast.
  2. `feetech_ros2_driver` on the Pi 5 for the real arm.
  3. `mujoco_ros2_control` with an MJCF of the SO-101 for sim. MuJoCo Menagerie / LeRobot's SO-101 MJCF is a likely source, but I did not verify this.
  4. Switch between sim and real by changing the `<hardware><plugin>` in the ros2_control xacro.
- The MJCF and URDF joint names and limits must match. Calibration offsets from LeRobot (EEPROM) must agree with URDF zero positions.

### Gaps
- I did not verify a ready-made SO-101 MJCF plus mujoco_ros2_control launch.
- I did not confirm the exact servo model list in feetech_ros2_driver's README.
- There is no official HuggingFace LeRobot↔ROS 2 bridge. Only community bridges exist (nimiCurtis, legalaspro).

## Q4. Behavior trees and task planning for manipulation

### Takeaway
For a single-arm "pick at X, place at Y" task, use BehaviorTree.CPP (v4.x, MIT) with Groot2 for visualization. Leaf nodes call MTC or MoveIt actions and gripper actions. PlanSys2 adds PDDL symbolic planning and is supported on Jazzy, but it is more than a single pick-and-place needs. py_trees_ros is the Python alternative. SkiROS2 is research-oriented and has been inactive since mid-2025.

### Cited Findings
- BehaviorTree.CPP features: async non-blocking actions, reactive behaviors, XML-defined trees, runtime-loadable plugins, built-in logging. It is MIT licensed and ROS-agnostic at its core with ROS 2 integration. Docs default to v4.11 — [behaviortree.dev](https://www.behaviortree.dev/). The repo has 4.3k stars and was last pushed 2026-11-13 — [GitHub](https://github.com/BehaviorTree/BehaviorTree.CPP)
- Groot2 offers a visual editor, real-time monitoring, log replay, breakpoints and fault injection — [behaviortree.dev](https://www.behaviortree.dev/)
- PlanSys2 is a PDDL-based planning system for ROS 2, inspired by ROSPlan (IROS 2021 paper), under Apache-2.0. It has CI badges and branches for Humble, Jazzy (`jazzy-devel`), Kilted, Lyrical and Rolling, and was last pushed 2026-12-02 — [PlanSys2/ros2_planning_system](https://github.com/PlanSys2/ros2_planning_system)
- py_trees_ros was last pushed 2026-09-15 (235 stars) — [splintered-reality/py_trees_ros](https://github.com/splintered-reality/py_trees_ros)
- SkiROS2 is a skill-based platform with knowledge representation, planning and reasoning. Last push 2025-06-09 — [RobotLabLTH/SkiROS2](https://github.com/RobotLabLTH/SkiROS2)

### Inferences
- Example tree: `Sequence[ DetectObject → PlanPickMTC → ExecuteTask → PlanPlaceMTC → ExecuteTask ]`, wrapped in `RetryUntilSuccessful` with a `Fallback` to a recovery or home pose.
- If the target comes from an LLM or VLA layer, the BT is a good safety boundary. The model chooses targets and the BT and MoveIt validate and execute them.
- PlanSys2 becomes worthwhile only for multi-object or multi-step goals, such as sorting N objects. Its executor already runs actions via BehaviorTree.CPP. I know this from background knowledge and did not verify it this session.

### Gaps
- I did not fetch Groot2 free vs PRO licensing terms.
- I did not confirm BehaviorTree.ROS2's Jazzy release status from a primary source.
- PlanSys2 docs (plansys2.github.io) did not render for scraping, so planner backends (POPF/TFD) and the BT-executor details are unverified.

## Q5. NVIDIA Isaac ROS (cuMotion, FoundationPose)

### Takeaway
None of the setup's machines can run cuMotion or other Isaac ROS GPU packages. They need an NVIDIA GPU (Jetson Orin/Thor, an x86 Ampere-or-newer GPU, or DGX Spark), and neither the Mac M2 nor the Pi 5 has one. The current release also targets ROS 2 **Lyrical**, not Jazzy. A remote GPU box could host perception (e.g. FoundationPose) and stream poses back.

### Cited Findings
- cuMotion requirements: Jetson Thor/Orin with JetPack 7.2, **or** x86_64 with an Ampere+ NVIDIA GPU (8 GB or more), Ubuntu 24.04, CUDA 13.2+ and driver 595+, **or** DGX Spark. It is distributed for ROS 2 **Lyrical** — [Isaac ROS cuMotion docs](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_cumotion/index.html)
- Features: `isaac_ros_cumotion_moveit` exposes cuMotion as a MoveIt 2 planner plugin. It also offers IK and trajectory actions, optional nvblox SDF reconstruction from depth, a robot segmenter that filters the robot out of depth, and object attachment. A "custom manipulators" tutorial exists — [same](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_cumotion/index.html)
- Repo last pushed 2026-11-18 — [NVIDIA-ISAAC-ROS/isaac_ros_cumotion](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_cumotion)

### Inferences
- The Mac host and Pi 5 should use CPU MoveIt (OMPL plus Octomap). If the user already rents RunPod GPUs, FoundationPose or a VLA could run there and publish `PoseStamped` targets over the network. cuMotion on a pod controlling a local arm adds latency and DDS-over-WAN complexity, so it is not recommended.

### Gaps
- I did not fetch FoundationPose's specific requirements. It is assumed to have the same NVIDIA GPU requirement as other Isaac ROS packages.
- I did not determine whether a Jazzy-compatible older Isaac ROS release (3.x) is still supported.

## Q6. Resource needs: MoveIt 2 on a Pi 5 and in Docker (Colima) on a Mac M2, plus arm64 issues

### Takeaway
MoveIt 2 Jazzy has official arm64 binaries (Ubuntu 24.04, Tier 1), so it installs on a Pi 5 and in an arm64 Linux container on the M2 without emulation. I found no published Pi 5 MoveIt benchmarks. Running planning and RViz on the Mac container and keeping ros2_control plus the Feetech driver on the Pi 5 looks most sensible. The main Mac pain points are RViz/GUI display from the container and DDS discovery across the Colima VM boundary.

### Cited Findings
- ROS 2 Jazzy gives arm64 Tier 1 support. On a Pi, use 64-bit Ubuntu 24.04 with binaries, or Raspberry Pi OS with ROS in Docker (Debian is Tier 3) — [ROS 2 Jazzy: Installing on Raspberry Pi](https://docs.ros.org/en/jazzy/How-To-Guides/Installing-on-Raspberry-Pi.html)
- MoveIt 2 has binaries for Jazzy and Rolling on Ubuntu 24.04 — [MoveIt binary install](https://moveit.ros.org/install-moveit2/binary). RoboStack also publishes linux-aarch64 Jazzy MoveIt builds — [anaconda robostack-jazzy](https://anaconda.org/channels/robostack-jazzy/packages/ros-jazzy-moveit-ros-benchmarks/files)
- Clearpath warns that MoveIt "can require significant resources" for complex trajectories and documents running MoveIt on a remote PC rather than the robot computer — [Clearpath remote manipulation docs](https://docs.clearpathrobotics.com/docs/ros/tutorials/manipulation/remote)
- On Mac/Apple Silicon, `osrf/ros:jazzy-simulation` has an ARM setup gist. A Discourse user reports running a Jazzy devcontainer on an M2 without problems. Community multi-arch (amd64/arm64) images bundle MoveIt 2 and RViz 2 — [coolbotic gist](https://gist.github.com//coolbotic/28db32f34ecb560aece100dcccb439e9); [ROS Discourse thread](https://discourse.ros.org/t/running-ros-noetic-in-docker-a-practical-guide-for-simulation-and-teleoperation/42572/4); [joinnecto/rosemary](https://hub.docker.com/r/joinnecto/rosemary)
- Reported arm64 issues: rosdep and ros2 CLI commands are notably slower in an ARM Jazzy Docker image — [uni-bremen issue #5](https://gitlab.informatik.uni-bremen.de/CIRDAN/docker_images/-/issues/5). RViz on Apple Silicon has needed workarounds, and a VM (UTM/Parallels) was suggested when GUI tools misbehave — [ROS2 on Apple Silicon blog](https://nikhil-singhal-06.github.io/portfolio/blog/ros2-on-apple-silicon)
- An RViz "no planning library available" error on Jazzy with moveit-core 2.12.4 was reported. It is not clearly arm64-specific — [NVIDIA forum](https://forums.developer.nvidia.com/t/rviz-no-planning-library-available-and-controller-manager-node-missing-in-ros-2-jazzy/359733)

### Inferences
- Suggested split:
  - **Pi 5**: `ros2_control` (`controller_manager`, `joint_trajectory_controller`, `feetech_ros2_driver`) at 50–100 Hz, plus camera drivers. MoveIt `move_group` could also run here for a 5-DoF arm, since planning cost is modest, but this is unbenchmarked.
  - **Mac M2 / Colima container**: MuJoCo sim (`mujoco_ros2_control`), `move_group`, MTC, BT, RViz (via web or noVNC/Foxglove, or X11), and perception.
- Colima networking: DDS multicast usually does not cross the Colima VM to the LAN. Expect to need host networking inside the VM, a Zenoh bridge (`rmw_zenoh`, which Jazzy supports), or a FastDDS discovery server to reach the Pi. This is unverified for Colima specifically.
- The user's memory notes say Mac Docker compose/buildx plugins are broken, so use plain `docker run` with arm64 `ros:jazzy` images. Native arm64 avoids Rosetta/QEMU slowdowns.
- MuJoCo rendering inside a headless container needs OSMesa/EGL. MuJoCo can also run natively on macOS and bridge to ROS, but `mujoco_ros2_control` is Linux-packaged.

### Gaps
- I found no measured MoveIt 2 planning times or memory use on a Raspberry Pi 5.
- I found no Colima-specific reports of DDS discovery between the container and the Pi.
- I found no reports of mujoco_ros2_control running on arm64 Linux (it is built for Jazzy, but arm64 binary availability was not verified).
