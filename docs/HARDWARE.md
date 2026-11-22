# Low-cost hardware

## Minimum bill

| Item | Choice | Reason |
| --- | --- | --- |
| Arm | SO-101 follower | Low-cost open software and known LeRobot path |
| Gripper | Stock servo gripper, rubber/flat pads | Cheapest starting point; measure failure before redesign |
| Camera | Fixed USB webcam | Board stays in view; no depth needed initially |
| Computer | Existing Mac M2 | Native MuJoCo, vision, logging, inference |
| Mount | Rigid desk clamp/base | Repeatability matters more than arm reach |
| Board | Fixed printed board or thin rigid plate | Stable calibration target |

## Gripper decision

Stock gripper first. Chess pieces are easier if pieces have a stem or flat side and board has clearance. If thin pieces fail, test in order: rubber pads, lower approach speed, piece tray/edge exposure, then custom parallel jaws. Do not buy a dexterous hand for this task.

## Hardware acceptance tests

- 20 repeated picks from each region.
- At least 95% grasp success before chess automation.
- Placement error recorded in millimeters.
- E-stop and power-off recovery tested.
- Arm clamp does not shift under worst planned acceleration.
