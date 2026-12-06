# Build plan

## Goal

Desktop arm with camera and gripper, optimized for low cost and reliable pick/place. Chess is first complete application.

## Architecture

`camera -> board/object perception -> task state -> motion planner -> safety gate -> arm driver -> placement verification`

MuJoCo and hardware implement the same task-level interfaces. ROS 2 Jazzy is the integration layer; Mac-native processes own USB camera/serial first, while Colima hosts ROS tooling.

## Phases

### 0 — Baseline (now)

- Existing MuJoCo scene moves one block to 3x3 cells.
- Add tests, explicit interfaces, resource manifest, and repeatable commands.
- Measure Mac M2 headless simulation and local vision latency.

### 1 — Hardware minimum

- One SO-101 follower arm, ParaFlex gripper, rigid clamp, wrist camera.
- Manual cell command before chess integration.
- Calibrate joint zeroes, camera plane, board corners, and gripper opening.

### 2 — Perception and verification

- Use ArUco/AprilTag board corners or fixed fiducials.
- Detect pieces with classical color/shape methods first.
- Verify source became empty and destination contains expected piece after move.
- Log pick success, placement error, retries, and cycle time.

### 3 — ROS 2 bridge

- `desktop_arm_msgs`: task/status messages.
- `desktop_arm_perception`: camera and board state.
- `desktop_arm_motion`: planning and safety gate.
- `desktop_arm_hardware`: SO-101 transport.
- Launch sim and hardware with same task API.

### 4 — Chess application

- Read board state from camera plus user-confirmed starting position.
- Use `python-chess` for legal moves and FEN.
- Start with local/manual move input. Add chess.com integration only through an explicit, permitted interface; no credential scraping or anti-cheat bypass.
- Arm executes opponent move, verifies board, then waits for user move.

### 5 — Edge AI, only if needed

- Benchmark deterministic vision first.
- Compare small local detector/segmenter on Mac M2 using end-to-end latency, RAM, CPU/GPU usage, and accuracy.
- Learned policy is last resort; camera calibration + geometric planning likely wins for fixed chessboard.

## First hardware recommendation

SO-101 follower + ParaFlex gripper (printed, same servo) + fixed USB webcam + Mac M2 + rigid clamp. Avoid leader arm, depth camera, GPU SBC, and other custom grippers until measured failure requires them.

## Open decisions

- Exact arm source and delivered price.
- Chessboard dimensions, piece geometry, and whether pieces have magnets.
- Camera mounting location and lighting.
- ROS 2 message/API boundary.
- Allowed chess.com workflow and account policy constraints.
