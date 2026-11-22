# System architecture

## Interfaces

- `Observation`: timestamp, RGB/depth optional, calibration ID.
- `BoardState`: board pose, piece poses, confidence, FEN candidate.
- `Move`: source square, destination square, promotion/capture metadata.
- `PickPlaceGoal`: object pose, target pose, approach height, gripper mode.
- `MotionResult`: status, error, joint trace, placement error, timings.

## Control loop

1. Capture frame.
2. Estimate board/object state.
3. Validate state and choose move.
4. Convert board coordinates to tabletop frame.
5. Check reachability and collision envelope.
6. Approach, grasp, lift, transit, place, retreat.
7. Capture verification frame.
8. Retry or stop safely on mismatch.

## Frames

`camera -> board -> table -> arm_base -> tool`. Store transforms with calibration version. Never use pixel coordinates directly in motion code.

## Safety gate

All hardware motion passes one gate checking enabled state, joint limits, workspace, velocity, gripper force, and emergency-stop state. Simulation can bypass physical E-stop only through an explicit sim flag.

## Model strategy

Classical geometry first: fiducials + homography/plane calibration + color/shape segmentation + analytical IK. Small local model only for ambiguous piece detection. No general VLM in the real-time control loop.
