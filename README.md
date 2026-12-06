# Desktop Arm

Project rules live in [AGENTS.md](AGENTS.md); code style in [CLAUDE.md](CLAUDE.md). Start with [docs/PLAN.md](docs/PLAN.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/HARDWARE.md](docs/HARDWARE.md), and [docs/SIMULATION.md](docs/SIMULATION.md).

## Development checks

```sh
make lint
make test
git diff --check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch, PR, cleanup, and main-protection rules. Upstream model links and the fetch command are in [docs/RESOURCES.md](docs/RESOURCES.md).

A low-cost desktop arm for moving small objects and playing tabletop games.
The first task moves a 36 mm block from a pickup area to a chosen tic-tac-toe
cell. The simulated jaws carry the block using contact and friction.

## Run the simulation

Use Python 3.11 or 3.12. On macOS, run MuJoCo natively.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt   # installs the desktop_arm package (editable)
make fetch-resources                              # SO-101, ParaFlex, Robonine models
python -m desktop_arm.block_demo --cell b2
mjpython -m desktop_arm.block_demo --viewer --camera --cell c3
mkdir -p captures
mjpython -m desktop_arm.block_demo --camera --cell b2 --save-frame captures/b2-final.ppm
```

On Linux, use `python` for the viewer command. The default headless run takes
the starting block position from MuJoCo. With `--camera`, the controller uses
the orange block's position in the simulated overhead RGB image and a known
block height. Each invocation resets the scene and plays one move.

An episode passes if the block clears 75 mm during the lift, comes to rest
at desk height, and finishes within 18 mm of the target cell center. The
command prints the placement error and returns a nonzero exit code on failure.
Use `--save-frame` when live viewer is unavailable; it writes a final overhead PPM frame.

```sh
for cell in a1 a2 a3 b1 b2 b3 c1 c2 c3; do
  python -m desktop_arm.block_demo --cell "$cell" || break
done
```

The starter MJCF uses a base yaw joint, three pitch joints, and two sliding
jaws. Arm-link collisions are simplified. The model is for developing the
task and testing contact grasps. For hardware deployment, use the upstream
[SO-101 MJCF and URDF](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)
and replace the demo's inverse kinematics and jaw command with the calibrated
SO-101 equivalents. Keep board coordinates and the pick/lift/place sequence.

## Cheapest practical hardware path

| Part | Start with |
| --- | --- |
| Arm | One SO-101 follower. It runs from software commands, so a leader is optional. |
| Gripper | [ParaFlex](https://github.com/FrederikHasecke/paraflex-gripper): printed parallel jaws with TPU Fin Ray fins, same STS3215 servo as the stock jaw. Simulated in `desktop_arm.chess_sim`. |
| Camera | The 32x32 mm USB camera module in the ParaFlex wrist holder (~$10–15). It is the only camera. |
| Compute | Your current Mac for perception and policy inference. |
| Mounting | Clamp the arm to the desk. Use a rigid mount for the camera and a board that stays put. |

The [upstream bill of materials](https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts)
lists €124.30 in EU parts for one follower, including the controller, power
supply, clamps and tools. Add printed parts, a webcam if needed, and
shipping or VAT as applicable. Check delivered prices before ordering and
match the power supply to the specific servos in the kit.
The [LeRobot SO-101 guide](https://huggingface.co/docs/lerobot/so101)
covers assembly, USB serial setup, and joint calibration.

For game pieces, use blocks or taller tokens with flat grip faces. For thin
pieces, try a small tray or holder that exposes an edge before redesigning the
jaw. Record repeated pick success and placement error with the gripper
to see whether the jaw, camera, or calibration limits performance.

## Tell the arm what to do

Typed commands drive the SO-101 + ParaFlex in MuJoCo: the wrist RGB-D camera (the only
camera) finds the objects from a survey pose, the command is grounded in what it sees, and the arm picks and places. See
[docs/LANGUAGE_CONTROL.md](docs/LANGUAGE_CONTROL.md).

```sh
python -m desktop_arm.tabletop "put the red cube on the white plate" "stack the blue cube on the red cube"
python -m desktop_arm.tabletop                 # interactive prompt: arm> pick up the yellow cylinder
mjpython -m desktop_arm.tabletop --viewer      # watch it live
python -m desktop_arm.tabletop "pick up the blue cube" --record captures/demo.mp4   # MP4 + captions
```

## ROS 2 (Jazzy on Colima)

The same sim runs as a ROS 2 node with a `pick_place` action, `list_objects` service,
`joint_states` and a wrist camera topic. See [docs/ROS2.md](docs/ROS2.md).

```sh
scripts/ros up                                   # Colima + container + colcon build
scripts/ros sim                                  # terminal 1: the sim node
scripts/ros say "put the red cube on the white plate"   # terminal 2
scripts/ros objects
```

Keep USB serial and the webcam on the Mac for the real arm; the container runs ROS and
the simulation.

## From the demo to the desk

1. Swap in the upstream SO-101 model. Check joint directions, reachable
   board cells, gripper opening, and approach clearance against the real arm.
2. Start with one manual cell command and position-tagged board corners.
   Calibrate the camera and map pixel coordinates to tabletop coordinates.
3. Run the same movement sequence through a calibrated LeRobot follower
   driver. Start with low speeds, a clamped base, and light blocks.
4. Add game state and select a free cell. Use the camera to verify the
   placement before advancing the turn.
5. Benchmark classical vision and a small local detector on the Mac using
   pick success and inference latency. Consider a dedicated edge device if
   the arm needs to run untethered.
