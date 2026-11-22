# Desktop Arm — agent rules

## Mission

Build the cheapest reliable desktop robotic arm that can pick/place game pieces and household objects. First real task: observe a chessboard, receive a legal move, move one piece, verify placement. This is a personal utility project, not a portfolio demo.

## Engineering principles

- Follow Andrej Karpathy-style rules: make the smallest working end-to-end loop; keep code readable and inspectable; prefer boring deterministic components; measure before optimizing; keep one obvious source of truth; remove abstractions that do not earn their cost.
- Hardware cost and repeatability beat novelty. Start with classical geometry and color/marker vision before adding a learned policy.
- Simulation must mirror hardware interfaces. Any controller that cannot be tested in MuJoCo first is suspect.
- Every experiment records command, observation, latency, success/failure, and calibration version.
- Keep hardware drivers behind interfaces. Never mix camera perception, chess rules, IK, and servo transport in one script.
- Safety first: low speed, low force, reachable workspace checks, emergency stop, current/temperature limits, and no unattended first runs.
- Do not add cloud inference or a large model without a measured reason. Mac M2 local inference is the default.

## Required domain knowledge

- ROS 2 Jazzy: packages, launch, parameters, TF2, `sensor_msgs`, `geometry_msgs`, actions, QoS, rosbag, and `ros2_control` where useful.
- MuJoCo: MJCF, actuator semantics, contacts, free joints, camera rendering, state reset, deterministic rollout, and sim-to-real calibration.
- Low-cost arm control: SO-101/compatible servo bus, joint calibration, limits, USB serial, gripper force, and recovery.
- Robotics math: frames, hand-eye/table calibration, workspace checks, IK, interpolation, grasp approach/retreat, and placement verification.
- Chess: legal move generation, FEN/PGN, board coordinate mapping, and explicit user-approved online interaction. Do not automate chess.com browser actions until terms, authentication, and anti-cheating implications are reviewed.

## Repo rules

- Python 3.11+; type hints on new public APIs; small modules; no notebook-only logic.
- Every module, class, and public function gets a concise docstring stating purpose, inputs/outputs, and failure behavior where non-obvious.
- No redundant code, duplicate constants, speculative abstractions, commented-out code, dead imports, unused variables, or unreachable branches. Delete stale code; do not preserve it “for later.”
- Before adding a helper, search for an existing equivalent. Before adding a dependency, prove standard library or existing dependency cannot do the job.
- Keep functions single-purpose and short enough to test. Prefer explicit data flow over hidden global state.
- Run formatter/linter/type checks when configured. New warnings are failures; do not suppress warnings without a narrow reason and comment.
- Use `src/` for reusable code, `tests/` for tests, `sim/` for MuJoCo assets, `ros2_ws/src/` for ROS packages, and `docs/` for decisions.
- Do not commit secrets, cookies, camera captures, serial identifiers, or large generated artifacts.
- Pin or upper-bound dependencies. Update `requirements.txt` only with a reason and a reproducible test.
- Run focused tests first, then the full relevant check. Keep headless simulation available on CI.
- Before hardware motion: validate joint limits, workspace, speed, gripper opening, and emergency stop.
- Prefer reversible edits. Never overwrite user changes or reset git state.

## Cleanup policy

- Every feature change includes nearby cleanup when it removes or replaces code.
- At end of each milestone, search for unused symbols, duplicate config, stale docs, obsolete assets, and untracked generated output.
- Keep `main` green. Do not merge failing tests, lint, type checks, or documentation links.
- Record intentional technical debt in a GitHub issue with owner, reason, and exit condition. No vague TODOs.

## Definition of done for a feature

1. Interface and failure modes documented.
2. Headless MuJoCo test or unit test added.
3. Hardware behavior has a dry-run path.
4. Logs expose latency and success metrics.
5. README/docs updated with exact run command.

## Current scope order

1. MuJoCo pick/place baseline.
2. Camera/table calibration and board perception.
3. SO-101 driver and safe manual move.
4. ROS 2 Jazzy bridge.
5. Chess state + move planner + placement verification.
6. Local edge-AI benchmark only if classical pipeline is insufficient.

## GitHub workflow

- Work in a short-lived branch; open an issue for non-trivial work; link issue in PR.
- `main` is protected: PR required, CI required, branch up to date before merge, no force-push, no direct pushes, and at least one review for hardware-affecting changes.
- Squash merge small changes. PR must state tests run, hardware risk, rollback path, and docs updated.
- Never commit secrets, credentials, chess.com cookies/tokens, or personal camera data.
