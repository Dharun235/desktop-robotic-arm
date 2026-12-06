# Upstream resources

Resources are referenced, not copied into git unless needed for a reproducible test.

- SO-ARM100/SO-101 models and assembly: <https://github.com/TheRobotStudio/SO-ARM100>
- SO-101 simulation assets: <https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101>
- ParaFlex gripper (Apache-2.0) CAD, MJCF, LeRobot dataset/policy: <https://github.com/FrederikHasecke/paraflex-gripper>
- Robonine parallel gripper (CERN-OHL-P-2.0 / Apache-2.0) URDF and STLs: <https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper>
- LeRobot SO-101 guide: <https://huggingface.co/docs/lerobot/so101>
- ROS 2 Jazzy docs: <https://docs.ros.org/en/jazzy/>
- MuJoCo docs: <https://mujoco.readthedocs.io/>
- python-chess: <https://python-chess.readthedocs.io/>

Run `scripts/fetch_resources.sh` to download selected upstream model files into ignored `resources/`. Check licenses and upstream revisions before redistribution.
