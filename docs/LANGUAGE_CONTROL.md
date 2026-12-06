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
   Perception then looks for exactly those words.
2. **Find** (`perception.py`): the wrist camera is the only camera. The arm moves to a
   survey pose (camera 0.33 m above the table, looking down, gripper closed) and takes an
   RGB-D frame at three shoulder-pan angles (0, ±0.45 rad; the sweep covers |y| < 0.27 m).
   The robot's own pixels are masked (its orange fins were taken for an "orange android").
   `perception.find` is a closed loop with progress for each try:
   - prompts: the user's words first, then YOLOE-vocabulary labels: YOLOE's text encoder
     shortlists the 30 closest of its 4585 names, GLiNER2 orders them using the whole
     sentence ("little plumber figure" -> figurine; "lion" -> tiger, mountain lion);
   - each prompt runs YOLOE-26m (open vocabulary, 960 px, ~0.2 s per view) on every view;
   - each hit is cut out and checked by SigLIP2-base-384 (image-text match, 68 ms); it
     counts only at a score of 0.03 or more, so a wrong object or an absent one is
     rejected and the next prompt is tried.
   Measured on 12 phrases over three wrist views of the scanned scene: 6 right, 0 wrong,
   6 not found (without the check: 3 wrong). Small chat VLMs as the check (SmolVLM-256M/
   500M, LFM2.5-VL-450M) were near chance on these 100-150 px cut-outs. Two objects that
   both pass the check about equally (best score within 0.6x) make it ask "which?".
3. **Measure** (`localize.py` + `frames.py`): depth back-projected through the camera pose
   to world points. The mask's points above the table give position, top height and a
   principal-axis footprint (`width` = narrow side the gripper closes across, `length`);
   a mask whose median height is under 20 mm is a flat place target (dish), whose top is
   the surface things rest on. Everything else standing on the table, including a toy
   already in a dish, is an unnamed obstacle (`localize.obstacles`).
4. **Ground** (`grounding.py`): turns the relation into a goal: "on/in/into X" = X's
   centre at X's surface height (anywhere inside a dish counts); left/right/front/behind/
   beside = X's position offset by both objects' sizes. Rejects flat-as-object, too-wide,
   narrower-support and occupied goals, and goals outside the camera's reach, *before* the
   arm moves.
5. **Plan** (`planning.py`): the jaws close across the narrow side (either side when both
   fit), carry height from objects along the path, IK with lean fallbacks and
   self-collision rejection for every waypoint.
6. **Act with feedback** (`tabletop.py`, `sim.ArmController`, `monitor.py`): runs the
   waypoints while watching signals a real arm has. At the hover pose above the target the
   wrist camera looks again (depth blob nearest the target, robot masked; YOLOE missed the
   lion in this close view) and re-plans the grasp if the object is more than 3 mm from
   where the survey saw it (nudged 2 cm: corrected, placed on attempt 1). After
   lifting, the gripper servo load
   must show a grip (measured on primitives: cube 0.17, cylinder 0.08, empty 0.02;
   threshold 0.05).
   While carrying, a load drop for 0.1 s stops the motion. After placing, a fresh camera
   survey must find the object (same prompt, checked) at the goal. Any failure opens the gripper, parks, re-looks
   and re-plans, up to 3 attempts.
7. **Score** (sim only): pass/fail from MuJoCo state: both jaws in contact, lifted, placed
   within 10 mm, upright, resting on its support, nothing else moved more than 5 mm.
   The scene is six Google Scanned Objects (MuJoCo MJCF by kevinzakka, scans CC-BY 4.0,
   Google): toy school bus, Mario figure, lion, Android figure (scaled to fit the 50 mm
   gripper) and two saucers.

```sh
python -m desktop_arm.tabletop "put the toy lion on the orange saucer" \
  "put the little plumber figure on the orange saucer" "pick up the brown saucer" \
  "pick up the teddy bear" "pick up the little plumber figure" \
  "put it to the left of the toy school bus" --save-frames captures/tabletop
```

Result (2026-12-06, wrist camera only): lion into the orange saucer PASS on attempt 1
(4.6 mm); plumber into the same saucer refused (the lion is in the way); "brown saucer"
asks which (both saucers pass the check, 0.90 / 0.95); "teddy bear" refused after 6
prompts (every hit scored 0.000-0.004); plumber picked and held PASS; "left of the toy
school bus" refused because the bus was not found: YOLOE saw it (0.61) but the check scored
0.024, under 0.03. Each try prints a progress line, e.g.
`finding the toy lion [#---] 1/4 'toy lion': seen (0.74), check 0.338 PASS`.
Directions are from the arm's view (left = +y, "in front of X" = between the arm and X).
While holding an object the raised arm hides part of the table, so the last pre-grasp view
is used. The same loop is the ROS `/pick_place` action (docs/ROS2.md).

Known limits: bare nouns often find nothing ("bus", "car", "mario"; "toy bus", "school
bus" work); the check rejected the real Android figure (score 0.002); picking a toy back out
of a dish fails (the jaws press the rim, so the load sensor wrongly reports a grip); at
hover, touching objects merge into one depth blob; the parked arm must not cover objects;
reach is ~0.31 m from the pan axis. YOLOE (Ultralytics) is AGPL-3.0.
