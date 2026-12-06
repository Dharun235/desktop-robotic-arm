# ROS 2 interface

ROS 2 Jazzy runs in a Linux container on Colima; the MuJoCo simulation runs inside it as a
node (headless OSMesa rendering). Robotics logic stays in the `desktop_arm` Python package;
the ROS packages only translate between it and topics, services and actions.

```text
 Mac terminal                  Colima VM: container desktop-arm-ros (ros:jazzy + mujoco)
 ─────────────                 ───────────────────────────────────────────────────────────
 scripts/ros say "..."  ──►  say (action client) ──► /pick_place ──► sim_node
                                                                     │  TabletopSim
 scripts/ros objects   ──►  say --list ──────────► /list_objects ──►│  camera → detect →
                                                                     │  parse → resolve →
 ros2 topic echo ...   ◄──  /joint_states, /wrist/image_raw     ◄────┘  IK → motion → check
```

## Packages (`ros2_ws/src/`)

| Package | Type | Contents |
| --- | --- | --- |
| `desktop_arm_interfaces` | ament_cmake | `action/PickPlace`, `msg/DetectedObject`, `srv/ListObjects` |
| `desktop_arm_ros` | ament_python | `sim_node` (the arm), `say` (CLI client), `launch/sim.launch.py` |

## Interfaces

| Name | Type | Notes |
| --- | --- | --- |
| `/pick_place` | action `desktop_arm_interfaces/action/PickPlace` | goal: `command` (typed text); feedback: `stage` (detect, plan, approach, align, grasp, lift, carry, place, release, park, check, recover); result: `success`, `summary`, `message` (incl. attempts and sensed problems), `error_mm`. One goal at a time; others are rejected. |
| `/list_objects` | service `desktop_arm_interfaces/srv/ListObjects` | colour, kind, top-centre point, width, height, yaw of each detected object; moves the arm to the survey pose to look (last view while busy or holding) |
| `/joint_states` | `sensor_msgs/JointState` | 5 arm joints (rad) + `paraflex_left_jaw` slide (m); 25 Hz sim time while moving, 25 Hz wall clock while idle |
| `/wrist/image_raw` | `sensor_msgs/Image` (rgb8, 320x240) | wrist camera, the only camera; 2 Hz sim time while moving, and after each goal |

Parameters of `sim_node`: `realtime` (default `true`: physics paced to the wall clock so
topics look like a real arm; `false` runs as fast as possible), `joint_state_hz`,
`image_hz`, `llm` (Ollama model name for free-form phrasing; empty = rule-based parser).
World frame: arm base on a 100 mm riser, facing +x, z up.

## Run

```sh
scripts/ros up            # once per boot: Colima, image build, container, colcon build
scripts/ros sim           # terminal 1 (Ctrl-C stops)
scripts/ros say "put the red cube on the white plate"     # terminal 2
scripts/ros say "stack the blue cube on top of the red cube"
scripts/ros objects
scripts/ros shell         # then e.g. ros2 topic echo /joint_states --once
scripts/ros down
```

Plain `ros2` works too, from `scripts/ros shell`:

```sh
ros2 action send_goal --feedback /pick_place desktop_arm_interfaces/action/PickPlace \
  "{command: 'pick up the yellow cylinder'}"
ros2 service call /list_objects desktop_arm_interfaces/srv/ListObjects
```

`ROS_DOMAIN_ID=42` inside the container. Only `docker` and `colima` are needed on the
Mac (no Compose plugin). `make fetch-resources` must have been run on the Mac first: the
repo, including `resources/`, is mounted at `/workspace`.

## Free-form phrasing with a local LLM (optional)

The rule-based parser handles "put/move/stack X on/left of/... Y" and "pick up X". For
other phrasing, run Ollama on the Mac and pass a model:

```sh
ollama pull qwen2.5:1.5b
OLLAMA_HOST=0.0.0.0 ollama serve          # listen beyond localhost so the VM can reach it
scripts/ros sim llm:=qwen2.5:1.5b
```

The container reaches the Mac at `host.lima.internal` (`OLLAMA_URL`). The LLM only fills
the same `Task` schema; the result is still checked against what the camera sees.

## Real arm (next)

Keep USB serial and the webcam on the Mac (no USB passthrough into the VM). The planned
hardware node runs natively on the Mac or the Pi 5 and implements the same `/pick_place`
action, so `say` and any higher-level node stay unchanged.
