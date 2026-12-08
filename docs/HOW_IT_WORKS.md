# How it works

```text
python -m desktop_arm.chooser  (this computer, not Docker)
  chooser.py            steps 2-5 behind a local HTTP API; PyTorch uses the GPU (MPS)

ros2 launch ros/sim.launch.py  (Docker)
  mujoco_ros2_control   MuJoCo physics (scene.xml from scene.py) behind ros2_control:
                        joint states, arm trajectory controller, jaw command, wrist camera
  robot_state_publisher URDF from robot_description.py (generated from the same MJCF)
  foxglove_bridge       everything to Foxglove on ws://localhost:8765
  arm_node.py           steps 1, 6 and 7, MoveIt 2 (MoveItPy) for every motion; asks
                        the chooser for steps 2-5; ticks the behaviour tree (tasks.py)

"put the lion on the saucer"   or two clicks in Foxglove's 3D panel
 1 survey      arm_node.py    MoveIt moves the wrist camera over the table; stereo.py depth
 2 understand  language.py    GLiNER2 copies the object words, the relation, the target words
 3 find        perception.py  YOLOE masks for the typed words, each checked by SigLIP2
                              (or a click: MobileSAM masks the clicked object)
 4 measure     localize.py    named masks → position, height, footprint; flat = dish
               heightmap.py   everything else: a height map of the table
 5 decide      grounding.py   goal on / next to the target; refuses flat, too wide, occupied
 6 grasp       grasp.py       grasp across the narrow side, grip and carry heights, tcp poses
 7 move        arm_node.py    pick_ik solves each pose, MoveIt checks collisions with the
                              robot, table, riser and height map, OMPL plans, ros2_control runs
```

`tasks.py` orders it all as a py_trees behaviour tree, ticked every 0.1 s: start once
(wait for the sensors and the chooser, survey), then per job choose, solve every pose,
pick, carry, place, survey again; a failed step stops the job and says why. Each step's
state is on /tree.

One job is one object and one destination. The plan is made from one survey and run as
planned: nothing re-aims or retries. `tabletop.py` holds steps 2-5 and needs no ROS;
`chooser.py` serves it to the node (JSON, arrays as .npy) so the models run outside Docker,
where a Mac's GPU is reachable.

Rules the code keeps:

- Decisions use only the wrist camera's colour images and the joint readings. The `side`
  camera is for watching.
- Nothing depends on the scene: objects come from `scenes/*.toml` and are found by sight.
- Everything after step 4 is in the world frame (MuJoCo's world = the URDF root `world`),
  metres, z up, the arm facing +x.

## Finding objects

The arm looks from a survey pose (camera 0.33 m above the table, gripper closed) at three pan
angles, covering |y| < 0.27 m. Its own pixels (fins, gripper) are masked: the robot draws
its model (arm on its riser at the table, nothing on the table) at its joint readings, as a
real robot would draw its URDF. At the survey views this differs from MuJoCo's own labelling
by 0-7 of ~170 000 pixels.

**Depth without a depth sensor.** At every look the arm takes a picture, turns its base a
little each way (camera shift 8.4 % of its height: 28 mm at the survey pose) and takes two
more. The joint angles give each camera pose, so each pair is calibrated stereo: OpenCV
rectifies it and matches it (SGBM). A height is kept only where both pairs agree within 3 mm;
the rest is the table. Plain faces match only near their edges and texture.

| Depth, survey views vs true depth | blocks | default scene |
| --- | --- | --- |
| object pixels measured | 49 % | 76 % |
| median height error | 0.8 mm | 1.1 mm |
| table pixels read > 1.5 mm high | 0.22 % | 0.86 % |

A monocular depth model (Depth Anything V2 Small, scaled to the table) was 15-29 mm off.

**Naming.** YOLOE is prompted with the user's words, then with vocabulary labels GLiNER2
ranks; every hit must pass the SigLIP2 check (score ≥ 0.03). For a dish, what stands on it is
painted over first (a lion on the saucer dropped "orange saucer" from 0.73 to 0.13; painted,
0.68). Two good matches of the same kind (both dishes or both objects) → it asks "which?".
A click instead: MobileSAM masks the clicked object.

**Locating.** Depth inside the mask gives the world points: position, top, footprint. Mask
pixels stereo did not measure take the height of the nearest measured one in the mask.

**Everything else is heights.** Planning needs where things stand and how high, not what
they are: the survey depth becomes a height map of 4 mm cells (median per cell, highest of the
views). A goal is refused when a cell in the object's footprint (plus 6 mm) stands more than
5 mm above the table or a stacked-on top, or, in a dish, more than 20 mm; the carry height
clears the highest cell along the path. Measured: no table cell above 0 mm, saucer floors
6-7 mm and rims 13 mm, toys 36-48 mm.

| Measured (M2, default scene) | |
| --- | --- |
| understanding a command | 62/65 test commands right, 230 ms |

## Moving

`grasp.py` gives the tcp poses: above the object, at the grip height, at the carry height;
then above the goal, at the place height, above again. Approach is straight down or leaned in
the arm's plane (a 5-joint arm cannot lean sideways); the first orientation that pick_ik
solves for every pose, without collision, is used. The place keeps the pick's orientation,
turned only about the pan axis, so the object lands standing as it stood; a spot that needs
another lean is refused before the arm moves. MoveIt then plans each move (OMPL
RRTConnect, time-optimal timing) and `arm_controller` runs it; the jaw is a position command
in metres on `gripper_controller`.

What MoveIt avoids: the arm itself (pairs never touching in 10 000 sampled poses skipped),
the table and riser (in the URDF), and the height map pooled into 1 cm columns. The object to
move is its own box the gripper may touch; after the grasp it rides on the gripper.

| Run (2026-12-08, M2: chooser native, ROS in Docker) | |
| --- | --- |
| put the toy lion on the orange saucer | placed upright on the saucer |
| survey (3 views x 3 pictures) | 25 s |
| reading and finding the objects | 17 s (in Docker, on its CPU: 56-61 s) |
| the motion, approach to retreat | 10 s |

The cameras render in software in the container, so they render once a second. YOLOE's
answers are remembered per view and prompt, so finding, measuring and marking an object run
it once per view.

## Logs

Every run of `arm_node` writes `logs/arm-<time>.log`, one line per decision:

```text
find 'toy lion': tried toy lion; accepted 'toy lion' in view 1 (match 0.244)
goal: move the toy lion on the orange saucer, place at (0.229, 0.162) on a 6 mm support
```

## Models and assets

| What | Licence |
| --- | --- |
| SO-101 + [ParaFlex](https://github.com/FrederikHasecke/paraflex-gripper) MJCF | Apache-2.0 |
| [Scanned objects](https://github.com/kevinzakka/mujoco_scanned_objects) | MIT; scans CC-BY 4.0 (Google) |
| GLiNER2-large, SigLIP2-base-384, MobileSAM | Apache-2.0 |
| YOLOE-26m (Ultralytics) | AGPL-3.0 |
| MoveIt 2, pick_ik | BSD-3-Clause |
| mujoco_ros2_control, ros2_control | Apache-2.0 |
| foxglove_bridge | MIT |

Research behind the choices: `reports/`.
