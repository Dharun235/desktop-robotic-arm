# Low-cost hardware

Arm, motor, and controller comparison: [ARM_SELECTION.md](ARM_SELECTION.md).

## Minimum bill

| Item | Choice | Reason |
| --- | --- | --- |
| Arm | SO-101 follower | Low-cost open software and known LeRobot path |
| Gripper | [ParaFlex](https://github.com/FrederikHasecke/paraflex-gripper) parallel Fin Ray gripper | Printed (PLA body, TPU fins), reuses the SO-101 gripper STS3215; verified in `desktop_arm.chess_sim` |
| Riser | 100 mm printed block under the arm base | ParaFlex body clears the shoulder on near squares (see SIMULATION.md) |
| Camera | Fixed USB webcam | Board stays in view; no depth needed initially |
| Computer | Existing Mac M2 | Native MuJoCo, vision, logging, inference |
| Mount | Rigid desk clamp/base | Repeatability matters more than arm reach |
| Board | Fixed printed board or thin rigid plate | Stable calibration target |

## Gripper decision

ParaFlex replaces the stock jaw: rack-and-pinion parallel jaws (50 mm stroke, ~7 N grip per
upstream) with compliant TPU Fin Ray fins that wrap round pieces. Same servo as the stock
jaw, so no extra purchase beyond 4× M3x30 screws and nuts. Symmetric jaws centre the piece
under the TCP, which removed every stock-jaw workaround in the sim. Move gently: fast jerks
make pieces slip in the fins. Do not buy a dexterous hand for this task.

For bigger objects, `desktop_arm.grippers` shows the
[Robonine parallel gripper](https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper)
(75 mm stroke in its URDF, ~$15–25 extra for rods and bearings, same servo) handles cans and
boxes, but its hard fingers let a pen pivot; use its soft Fin Ray finger remix. A 30 mm
suction cup + mini pump (~$10–15, switched from the Pi) is the only option here for flat
items (books, cards). See SIMULATION.md for the table.

## Camera

The ParaFlex mount includes a wrist camera holder for the common 32x32 mm USB camera module
(~$10–15); the sim has it as `wrist_cam`, and it is the only camera the tabletop pipeline
uses. It sees the whole workspace from a survey pose (0.33 m up, gripper closed so the fins
stay out of view, swept over three pan angles) and re-checks the target from the hover pose before the gripper closes.
Its pose comes from forward kinematics, so joint calibration errors show up as position
errors: calibrate joints and the camera-to-gripper transform before trusting it.

## Hardware acceptance tests

- 20 repeated picks from each region.
- At least 95% grasp success before chess automation.
- Placement error recorded in millimeters.
- E-stop and power-off recovery tested.
- Arm clamp does not shift under worst planned acceleration.
