# Typing what to do: VLA models vs. a planner + classical skills

Checked 2026-12-05. Question: which model lets you type "put the red cube in the box" and
have the SO-101 do it, running on the Mac M2 (16 GB)?

## What the VLA models need

No VLA works zero-shot on a new arm and camera setup. Each must be fine-tuned on
teleoperated demonstrations recorded on *this* arm (30–50 episodes per task family).

| Model | Params | Language | Fine-tune hardware | Runs on M2? | SO-101/SO-100 evidence |
| --- | --- | --- | --- | --- | --- |
| ACT | ~80 M | no (one task per checkpoint) | any 24 GB GPU, ~$1–3 cloud | yes, ~20 ms | 70% single-task SO-101 pick-place |
| **SmolVLA** | 450 M | yes | 24 GB GPU (~4 h A100 for 20k steps) | yes (MPS); ~1 s per chunk on laptop CPU, async helps | 90% in-dist / 50% out-of-dist SO-101 pick-place; 78% multi-task SO-100 |
| GR00T N1.7 | ~3 B | yes | 40 GB+ GPU | no (16 GB CUDA for inference) | strongest LIBERO (97%) |
| pi0.5 | ~3 B | yes | 70 GB full / 22.5 GB LoRA | no in practice (~12.8 s per step on laptop CPU) | best open-world generalization |

Sources: AY-Robots policy comparison (Aug 2026), SmolVLA paper (arXiv 2506.01844), MINERVA
(arXiv 2609.03715) laptop-CPU latencies, SO-101 VLA benchmark (arXiv 2606.08881: pi0.5,
SmolVLA, Wall-X beat ACT, but execution instability dominates failures on the SO-101).

## Recommendation

1. **Now, zero demonstrations:** language → local planner → verified skills.
   A small local VLM/LLM on the Mac turns the sentence into a structured command
   (`pick(red cube) -> place(box)`), an open-vocabulary detector finds the objects in the
   wrist camera image, and the MuJoCo-verified `pick_place` skill moves them. Precise
   (chess needs ±3 mm), debuggable, and runs on the M2.
2. **Later, for tasks scripting cannot do** (cloth, cluttered bins): record 50 episodes with
   a leader arm, fine-tune SmolVLA on a rented GPU (hours, a few dollars), run inference on
   the Mac. Train ACT on the same data first to prove the dataset.
3. Skip GR00T N1.7 and pi0.5 on this hardware: they need datacenter GPUs to fine-tune and
   are too slow or too large to run locally.

## Implemented: language → perception → verified pick-place (MuJoCo)

`desktop_arm.tabletop` runs option 1 end to end with zero demonstrations. Each step is its
own module (stages in `docs/ARCHITECTURE.md`):

1. **Understand** (`language.py`): a small extraction model (GLiNER2-large, 0.49 B
   params, Apache-2.0, CPU) fills three fields, each described in one line: the object to
   move, the reference object, and the relation (on, left, right, front, behind, beside,
   or none = pick and hold). It copies the user's own words, so any object name and
   phrasing work ("could you hand me the coffee mug", "drop it into the white tray"); "it"
   becomes the last object. Measured on 65 labelled instructions (25 held out): 62/65 fully
   right, median 230 ms. Compared: GLiNER2-base 60/65 at 67 ms but drops colour words;
   Qwen3-0.6B with a JSON prompt 50/65 at 630 ms; Qwen2.5-0.5B 23/40 at 400 ms.
   Grounding then matches the words to what the detector reports (today colour + shape,
   so "banana" is refused as unseen).
2. **See** (`perception.py`): the wrist camera is the only camera. The arm moves to a
   survey pose (camera 0.33 m above the table, looking down, gripper closed so the fins stay
   out of view) and takes an RGB-D frame at three shoulder-pan angles (0, ±0.45 rad; one
   view covers |y| < 0.21 m, the sweep |y| < 0.27 m); HSV colour classes and connected
   components, limited to pixels standing above the table.
3. **Measure** (`localize.py` + `frames.py`): depth back-projected through the camera pose
   to world points; top-face pixels give position, height and "stands on"; block vs
   cylinder from blob reach (square 0.707 vs disc 0.564 of sqrt(area)), block yaw from the
   farthest corner. Blobs cut by the image edge or with a top face under 200 mm² (corners of
   a hidden object) are dropped; the three views are fused, keeping each object's largest
   sighting (`localize.merge_views`). Measured: positions within 0.3 mm on the default scene.
4. **Ground** (`grounding.py`): rejects unseen, ambiguous, flat-as-object, too-wide,
   stack-on-smaller and occupied goals *before* the arm moves.
5. **Plan** (`planning.py`): grasp axis and opening, carry height from objects along the
   path, IK with lean fallbacks and self-collision rejection for every waypoint.
6. **Act with feedback** (`tabletop.py`, `sim.ArmController`, `monitor.py`): runs the
   waypoints while watching signals a real arm has. At the hover pose above the target the
   wrist camera looks again and re-plans the grasp if the object is more than 3 mm from
   where the survey saw it (it was nudged 3 cm: corrected, picked on attempt 1). After
   lifting, the gripper servo load
   must show a grip (measured: cube 0.17, cylinder 0.08, empty 0.02; threshold 0.05).
   While carrying, a load drop for 0.1 s stops the motion. After placing, a fresh camera
   survey look must find the object at the goal. Any failure opens the gripper, parks, re-looks
   and re-plans, up to 3 attempts.
7. **Score** (sim only): pass/fail from MuJoCo state: both jaws in contact, lifted, placed
   within 10 mm, upright, resting on its support, nothing else moved more than 5 mm.

```sh
python -m desktop_arm.tabletop "put the red cube on the white plate" \
  "move the yellow cylinder onto the purple plate" "stack the blue cube on top of the red cube" \
  "put the green cylinder to the left of the blue cube" "pick up the yellow cylinder" \
  "put it to the right" "put it behind the purple plate" --save-frames captures/tabletop
```

Result (wrist camera only): 7/7 PASS on attempt 1, placement errors 0.6–3.4 mm. Directions are from the arm's view
(left = +y, "in front of X" = between the arm and X). While holding an object the raised
arm hides part of the table, so the last pre-grasp view is used. The same loop is the ROS
`/pick_place` action (docs/ROS2.md).

Known limits: one colour per object type is assumed unique per command (otherwise it asks
"which?"); the parked arm must not cover objects; reach is ~0.31 m from the pan axis.
