# MuJoCo arm/gripper baseline

Current `sim/scene.xml` is a lightweight task model: 4 arm joints, two independently actuated parallel jaws, rigid tabletop, block contact, overhead camera, and position actuators. It is intentionally smaller than the mesh-heavy SO-101 model so controller iteration stays fast.

## Grasp acceptance

An episode passes only when all conditions hold:

- Both jaw geoms have nonzero MuJoCo contact force against the block.
- Block rises above 75 mm during lift.
- Block finishes at tabletop height.
- Placement error is below 18 mm.

This prevents a false pass where the arm moves over the target while the block remains ungrasped.

## Run

```sh
make test
./.venv/bin/python -m desktop_arm.block_demo --cell b2
mkdir -p captures
./.venv/bin/mjpython -m desktop_arm.block_demo --camera --cell b2 --save-frame captures/b2-final.ppm
```

Open `captures/b2-final.ppm` with Preview. Use `--viewer` for live MuJoCo only from a normal macOS desktop terminal; headless/remote shells can run physics but cannot create a CoreGraphics window.

Test multiple cells:

```sh
for cell in a1 a2 a3 b1 b2 b3 c1 c2 c3; do
  ./.venv/bin/python -m desktop_arm.block_demo --cell "$cell" || break
done
```

## Chess on the SO-101 + ParaFlex model

`desktop_arm.chess_sim` loads the ParaFlex SO-101 MJCF (`make fetch-resources` puts it in
`resources/paraflex/`), adds a 25 mm-square board (200 mm) and Staunton pieces from a FEN,
and plays one move: open, descend, close, lift, carry, place, release, park.

```sh
./.venv/bin/python -m desktop_arm.chess_sim --move e2e4
./.venv/bin/python -m desktop_arm.chess_sim --move g1f3 --save-frame captures/g1f3.ppm
./.venv/bin/mjpython -m desktop_arm.chess_sim --move g8f6 --viewer
```

Pass requires both fins touching the piece after closing, a lift above 10 mm, the piece
upright on the board, placement error < 6 mm and no other piece moved > 3 mm.
Result: all 40 opening pawn and knight moves for both sides, plus 10 bishop, queen and king
moves after 1.e4 e5, pass.

Geometry facts the planner depends on (measured in the model):

- Fin tips sit 9.3 mm past the `gripperframe` site; each jaw is at -1.7 mm at servo angle 0
  and moves 11.6 mm per radian. IK targets the fin-tip midpoint.
- The ParaFlex body is long enough to hit the shoulder link when the wrist folds back for
  near squares. The arm stands on a 100 mm printed riser, and squares closer than ~0.14 m
  from the base use an approach leaned up to 35° outward, in the arm plane (5-DOF arm).
  When leaned, the jaws close across the lean so both fins stay level; a leaned diagonal
  close pushed pieces ~2.5 mm.
- Among IK solutions the one nearest the previous waypoint is used, so the wrist never
  spins mid-descent and sweeps the fins through the piece.

## Gripper comparison: ParaFlex, Robonine, suction cup

`desktop_arm.grippers` runs the same pick, lift 50 mm, carry 100 mm, place cycle with three
end effectors on the SO-101 (same riser, same STS3215 arm actuators):

```sh
./.venv/bin/python -m desktop_arm.grippers
./.venv/bin/python -m desktop_arm.grippers --grippers robonine --objects can --save-frames captures/grippers
```

| Object | ParaFlex (50 mm, soft fins) | Robonine (75 mm, hard fingers) | Suction cup (30 mm, 15 N) |
| --- | --- | --- | --- |
| chess pawn | pass | pass | n/a: no flat top |
| chess king | pass | pass | n/a: no flat top |
| pen, lying | pass | **fail: pivots 39° in hard pads** | n/a: no flat top |
| 40 mm cube | pass | pass | pass |
| tea box 60x40x80 | pass | pass | pass |
| soda can 66 mm, 200 g | n/a: too wide | pass | pass |
| book 150x110x20, 300 g | n/a: too wide | n/a: too wide | pass |
| card 90x60x3 | n/a: too wide | n/a: too thin for fingers | pass |

"n/a" grasps are rejected by geometry rules before simulating (MuJoCo adhesion ignores
seal area, so cup feasibility is a rule: flat top >= 32 mm).

Model notes:

- Robonine comes from its upstream URDF. Its CAD-density link masses (upper arm 0.99 kg) are
  replaced with SO-101 masses plus 225 g for the gripper. MuJoCo turns the URDF
  `effort="1.5"` into a joint force clamp, which is removed (actuators limit force). Mesh
  collisions are convex hulls, which would fill the jaw gap, so the fingers collide as
  boxes measured from the clamp meshes. Jaw force is torque-limited to 15 N per side.
- Suction is the ParaFlex model with jaws removed, keeping its wrist camera.
- ParaFlex and suction have the ParaFlex wrist camera (`wrist_cam`, 640x480, 70° FOV);
  the Robonine URDF has no camera (its camera holder STL is not in the model).
  `--save-frames` writes the side view plus the wrist view where present.

## Language-driven tabletop pick and place

`desktop_arm.tabletop` (SO-101 + ParaFlex, wrist RGB-D camera only, coloured blocks, cylinders
and plates) executes typed commands; see [LANGUAGE_CONTROL.md](LANGUAGE_CONTROL.md) for the
pipeline and results and [ROS2.md](ROS2.md) for the ROS 2 action wrapping it.

## Code structure

All simulations share `desktop_arm.sim` (tabletop, physics options, rendering,
`ArmController`: IK pose search nearest the previous pose plus smooth motion with a
per-step hook), `desktop_arm.ik` (DLS IK, self-collision) and `desktop_arm.paraflex`
(measured gripper geometry).

## Next simulation work

1. Compare lightweight model against official SO-101 MJCF with its mesh assets.
2. Calibrate dimensions, joint limits, servo gains, and gripper opening from the real arm.
3. Wrist-camera refinement of the grasp position before closing.
