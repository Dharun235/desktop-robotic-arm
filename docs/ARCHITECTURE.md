# System architecture: modular language → motion pipeline

A typed command goes through separate stages. Each stage has one job, a typed output, and its
own test. You can swap any stage (extraction model, detector, DLS IK → MoveIt)
without touching the others. No end-to-end VLA: every step stays inspectable and testable
(why: `reports/ROS 2 language to motion options.md`).

```text
 "put the red cup left of the plate"
        │
 1 Language ─────► Task        what to do, with object names only (no geometry)
        │
 2 Perception ───► Detection2D what is in the image, in pixels (label, box, mask, score)
        │
 3 Depth / 3D ───► Object3D    where each object is: position, height, size, yaw (m)
        │
 4 TF ───────────► Object3D    the same object in the world (table) frame
        │
 5 Grounding ────► Goal        which object, where to put it (world frame, m)
        │
 6 Motion plan ──► Waypoints   grasp choice + collision-free joint waypoints
        │
 7 Control ──────► (motion)    timed trajectories → actuators, behind the safety gate
        │
 8 Verify ───────► CommandResult measured outcome; retry or stop
```

## Stages

| # | Stage | Input → output | Today (`src/desktop_arm/`) | Next upgrade |
| --- | --- | --- | --- | --- |
| 1 | Language | text → `Task` (object words, relation, target words) | `language.TaskReader` (GLiNER2-large field extraction, CPU, ~230 ms) | fine-tune GLiNER2 (LoRA) on logged commands if misses show up |
| 2 | Perception | RGB + words → `Detection2D` | `perception.find`: YOLOE-26m text prompts (the user's words, then YOLOE-vocabulary labels ordered by GLiNER2), each hit checked by SigLIP2-base-384 on its cut-out; progress per prompt | confirm close-up at hover; fine-tune the check on logged crops |
| 3 | Depth / 3D | mask + depth → `Object3D` | `localize.localize` (mask points above the table: position, top, principal-axis footprint; flat by median height) and `localize.obstacles` (unnamed blobs) | same maths on a real depth camera; monocular depth (Depth Anything V2) only as a fallback, scale fixed by the table plane |
| 4 | TF | camera frame → world frame | `frames.Camera` (`back_project`, `to_world`; pose from `sim.capture_rgbd`) | wrist camera pose from FK + hand-eye calibration (ArUco on the table); `tf2` in ROS |
| 5 | Grounding | `Task` + found objects → `Goal` | `grounding.resolve` (flat, too wide, no room, narrower support) | VLM pointing (Molmo / Qwen-VL) only for phrases the rules can't resolve, e.g. "left of the plate" |
| 6 | Motion planning | `Goal` → `Waypoint[]` | `planning.plan` (grasp axes, carry height, IK via `sim.ArmController.solve`, `ik.self_collides`) | keep DLS IK as the reference; add MoveIt 2 (KDL `position_only_ik`, MTC stages) when the real arm and obstacles arrive |
| 7 | Control | `Waypoint[]` → actuator commands | `sim.ArmController.move` (smoothstep in joint space) | ros2_control + `feetech_ros2_driver` on the real arm; safety gate below |
| 8 | Verify | gripper load + wrist camera → retry / done | `monitor` (wrist-camera alignment at hover, load after lifting, drop watch while carrying, survey re-look after placing) drives `TabletopSim.command` retries; MuJoCo ground truth only scores | STS3215 present-load register on the real arm |

Rules:

- Stages talk only through their output types. No stage reads another stage's internals or MuJoCo
  ground truth. Stage 8 in sim is the only exception, and only to score.
- Pixels never reach motion code; everything after stage 4 is in the world (table) frame, in metres.
- Each stage is a plain Python module with tests. ROS nodes wrap stages and add no logic.

## Data types

| Type | Module | Fields |
| --- | --- | --- |
| `Task` | `language` | action (`pick` / `place`), object words, relation (`on`, `left`, …), target words |
| `Detection2D` | `perception` | label (user's words), pixels (N×2 row, col), score, prompt that matched |
| `Camera` | `frames` | field of view, image size, pose (position, rotation) |
| `Object3D` | `localize` | label, prompt, kind (`object` / `flat`), x, y, top, base, width, length, yaw (world m / rad) |
| `Goal` | `grounding` | object, place xy (world), support top height, summary text, placement tolerance |
| `Waypoint` | `planning` | stage name, joint angles, gripper command, duration |
| `CommandResult` | `tabletop` | success, grasped, lifted, placement error (mm), upright, others moved (mm) |

## Frames

The only camera is `wrist_cam` on the gripper. It looks from a survey pose swept over three
shoulder-pan angles (whole workspace, gripper closed; views fused by `localize.merge_views`)
and from the hover pose above a target.

`camera_wrist` → `tcp` (fin-tip midpoint; z = approach, y = jaw travel) → `base` (arm base on
the riser, facing +x) → `world` (table). In sim the camera pose comes from the MuJoCo model; on
the real arm from forward kinematics plus a hand-eye calibration (camera → tcp, ArUco on the
table), which carries a calibration id.

## Safety gate (between 7 and the actuators)

Independent of every model: joint position, velocity and acceleration limits, a workspace box
checked with forward kinematics, MuJoCo self/table collision check of each waypoint, servo torque
and current limits on every joint, and a watchdog that stops the arm if commands stop. Sim may
skip only the physical E-stop, and only with an explicit sim flag.

## ROS 2 mapping (later)

| Stage | ROS 2 |
| --- | --- |
| 1 Language | service `/parse_command` (text → Task JSON) |
| 2–3 Perception + depth | `vision_msgs/Detection3DArray` on `/objects` |
| 4 TF | `tf2` static transforms from calibration |
| 5–6 Grounding + planning | action `/pick_place` (exists), later MoveIt 2 + MTC |
| 7 Control | ros2_control `joint_trajectory_controller` |

Perception models run natively on macOS (Metal), not inside the Colima container, which has no GPU
access.

## Build order

Each step must keep the 7 scripted tabletop commands passing (`tests/test_tabletop.py`).

1. Done: stage modules above; `TabletopSim` only orchestrates and verifies.
2. Done: closed loop. Each attempt checks gripper load after lifting, watches it while
   carrying, and re-looks after placing; a sensed problem opens, parks and retries from a
   fresh view (up to 3 attempts). Tested: object nudged 3 cm before the grasp, object
   knocked out mid-carry; both succeed on attempt 2.
   Then: wrist camera only. The arm looks from a survey pose and checks the target again at
   hover; the nudged object is now corrected before the grasp (attempt 1). The `side` camera
   in the sim is an observer view for videos, never an input.
3. Done: stage 2 is an open-vocabulary detector (YOLOE) with a SigLIP2 check; scanned toys and
   dishes (Google Scanned Objects) replace the coloured primitives.
4. Done: stage 1 is a small extraction model (GLiNER2), no grammar rules.
5. Stage 4: calibration-based transforms (needed before the real arm).
6. Stage 5: VLM pointing for relational phrases.
7. Stages 6–7: MoveIt 2 + ros2_control for the real arm, with the safety gate.

Background research: `reports/ROS 2 language to motion options.md`.
