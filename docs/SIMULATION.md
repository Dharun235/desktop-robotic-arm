# MuJoCo arm/gripper baseline

Current `scene.xml` is a lightweight task model: 4 arm joints, two independently actuated parallel jaws, rigid tabletop, block contact, overhead camera, and position actuators. It is intentionally smaller than the mesh-heavy SO-101 model so controller iteration stays fast.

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
./.venv/bin/python demo.py --cell b2
mkdir -p captures
./.venv/bin/mjpython demo.py --camera --cell b2 --save-frame captures/b2-final.ppm
```

Open `captures/b2-final.ppm` with Preview. Use `--viewer` for live MuJoCo only from a normal macOS desktop terminal; headless/remote shells can run physics but cannot create a CoreGraphics window.

Test multiple cells:

```sh
for cell in a1 a2 a3 b1 b2 b3 c1 c2 c3; do
  ./.venv/bin/python demo.py --cell "$cell" || break
done
```

## Next simulation work

1. Add a reusable task API instead of CLI-only control.
2. Add joint-state and contact logging.
3. Compare lightweight model against official SO-101 MJCF with its mesh assets.
4. Calibrate dimensions, joint limits, servo gains, and gripper opening from the real arm.
