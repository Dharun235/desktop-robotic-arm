# Desktop Arm

Project rules live in [AGENTS.md](AGENTS.md). Start with [docs/PLAN.md](docs/PLAN.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/HARDWARE.md](docs/HARDWARE.md), and [docs/SIMULATION.md](docs/SIMULATION.md).

## Development checks

```sh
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
python -m pip install -r requirements.txt
python demo.py --cell b2
mjpython demo.py --viewer --camera --cell c3
mkdir -p captures
mjpython demo.py --camera --cell b2 --save-frame captures/b2-final.ppm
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
  python demo.py --cell "$cell" || break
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
| Gripper | The stock servo-driven gripper. Try thin rubber pads and broad, flat-sided pieces first. |
| Camera | One spare or inexpensive fixed overhead USB webcam. Keep the entire board and pickup area in frame. |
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
jaw. Record repeated pick success and placement error with the stock gripper
to see whether the jaw, camera, or calibration limits performance.

## ROS 2 on Colima

The Compose service gives you a Jazzy shell for ROS development. MuJoCo can
run separately on the Mac. The service is a ROS environment for the future
bridge.

```sh
colima start
docker --context colima compose up -d
docker --context colima compose exec ros bash -lc 'source /opt/ros/jazzy/setup.bash && ros2 topic list'
docker --context colima compose down
```

Keep USB serial and the webcam on the Mac initially. Add a host process for
servo I/O and perception with an explicit connection to the ROS 2 container.
That layout avoids making USB passthrough and cross-VM DDS discovery prerequisites.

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
