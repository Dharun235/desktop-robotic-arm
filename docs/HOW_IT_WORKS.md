# How it works

```text
"put the lion on the saucer"
 1 understand  language.py    GLiNER2 copies the object words, the relation, the target words
 2 find        tabletop.py    depth segments named by SigLIP2; else YOLOE prompts checked by SigLIP2
               perception.py  (or a click: MobileSAM masks the clicked object)
 3 measure     localize.py    depth → world points: position, height, footprint; flat = dish
 4 frames      frames.py      camera → world
 5 decide      grounding.py   goal on / next to the target; refuses flat, too wide, occupied, out of view
 6 plan        planning.py    grasp across the narrow side, carry height, IK per waypoint
 7 move        sim.py         smooth joint motion
 8 check       monitor.py     wrist camera at hover, grip load, drop watch, re-look; retry up to 3x
```

Rules the code keeps:

- Decisions use only the wrist camera (RGB-D) and the gripper load. MuJoCo ground truth only
  scores the result. The `side` camera is for videos.
- Nothing depends on the scene: objects come from `scenes/*.toml` and are found by sight.
- Stages talk through typed outputs (`Task`, `Detection2D`, `Object3D`, `Goal`, `Waypoint`,
  `CommandResult`); pixels never reach motion code; everything after stage 4 is world frame,
  metres (z up, arm facing +x).

## Finding objects

The arm looks from a survey pose (camera 0.33 m above the table, gripper closed) at three pan
angles, covering |y| < 0.27 m. Its own pixels are masked.

1. **Segments first.** Everything more than 1.5 mm above the table is split into blobs (a toy
   standing on a dish is split off). Each blob is measured, embedded once by SigLIP2 and
   named from YOLOE's vocabulary. The names shown on the web page are only labels: typed words
   are matched against the image embeddings.
2. **Prompts as fallback.** YOLOE is prompted with the user's words, then with vocabulary
   labels GLiNER2 ranks; each hit must pass the SigLIP2 check (score ≥ 0.03). Two equally
   good matches → it asks "which?".

| Measured (M2, default scene) | |
| --- | --- |
| understanding a command | 62/65 test commands right, 230 ms |
| segment + name the table | 1.5–3 s for 3 views |
| find lion, plumber figure, bus | 0.06 s via segments, 12.4 s via YOLOE prompts |

## Moving and checking

At the hover pose the wrist camera looks again and re-aims if the object is more than 3 mm
off. After lifting, the grip load must show a grip (threshold 0.05; empty 0.02). A load
drop while carrying stops the motion. After placing, a fresh survey must see the object at
the goal. Any failure: open, park, look again, re-plan; up to 3 attempts.

## Results

| Command (2026-12-06) | Result |
| --- | --- |
| put the toy lion on the orange saucer | PASS, 4.3 mm |
| put the android figure on the orange saucer | PASS, 5.7 mm |
| pick up the little plumber figure | PASS |
| put the little plumber figure on the orange saucer (lion already on it) | refused: the lion is in the way |
| pick up the brown saucer | asks which: both saucers match |
| pick up the teddy bear | refused: not found |
| `--scene animals`: put the squirrel on the turquoise plate | PASS, 4.2 mm |
| `--scene animals`: pick up the panda figure | PASS |
| clicked lion → clicked saucer; clicked figure → table spot (web page) | PASS 4.3 mm; PASS 3.0 mm |

Limits: bare nouns often find nothing ("bus"; "toy bus" works); picking a toy back out of a
dish fails (the jaws press the rim); touching objects merge into one blob at hover; reach is
about 0.31 m from the pan axis.

## Dataflow (dora-rs + Rerun)

```text
say ── command ──► arm ── joints, qpos, wrist_image, survey_image, segments, table ──► viewer (Rerun)
 ▲                  │  ── measured, goal, stage, result ─────────────────────────────►
 └─ stage, result ──┘
```

`arm` runs `TabletopSim`, `viewer` logs to Rerun, `say` is a dynamic node that sends one
command (exit 0 pass, 1 fail or refused, 2 timeout). Nodes are transport only; message
formats are in `src/desktop_arm/dataflow/messages.py`. Env: `SCENE=<name>`, `REALTIME=0`
(physics as fast as possible), `RERUN_SAVE=run.rrd` (record instead of opening the viewer;
`rerun run.rrd` replays). One `daemon failed to receive finished signal` error at start-up,
before any `say` joins, is harmless.

## Logs

Every run writes `logs/<tabletop|web|dora>-<time>.log`, one line per decision:

```text
segments for 'toy lion': best 0.193 (lion), elsewhere 0.003
goal: move the toy lion on the orange saucer, place at (0.229, 0.163) on a 5 mm support
align: wrist camera sees the toy lion 3.9 mm off
result: PASS move the toy lion on the orange saucer: ... error=4.3 mm ...
```

## Other simulations

**Chess** (`chess_sim`): one move from a FEN with the ParaFlex on a 100 mm riser. Pass = both
fins touch, lift > 10 mm, piece upright, error < 6 mm, no other piece moved > 3 mm. All 40
opening pawn and knight moves for both sides and 10 bishop/queen/king moves pass.

**Grippers** (`grippers`): pick, lift 50 mm, carry 100 mm, place.

| Object | ParaFlex (50 mm, soft fins) | Robonine (75 mm, hard) | Suction cup (30 mm) |
| --- | --- | --- | --- |
| chess pawn, king | pass | pass | n/a: no flat top |
| pen, lying | pass | fail: pivots 39° | n/a |
| 40 mm cube, tea box | pass | pass | pass |
| soda can 66 mm | too wide | pass | pass |
| book, card | too wide | too wide / too thin | pass |

**Block demo** (`block_demo`): a small hand-written arm (`sim/scene.xml`), no downloads; CI
runs it. Pass = block lifted > 75 mm, back on the desk, < 18 mm from the cell centre.

## Models and assets

| What | Licence |
| --- | --- |
| SO-101 + [ParaFlex](https://github.com/FrederikHasecke/paraflex-gripper) MJCF | Apache-2.0 |
| [Robonine gripper](https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper) URDF | CERN-OHL-P-2.0 / Apache-2.0 |
| [Scanned objects](https://github.com/kevinzakka/mujoco_scanned_objects) | MIT; scans CC-BY 4.0 (Google) |
| GLiNER2-large, SigLIP2-base-384, MobileSAM | Apache-2.0 |
| YOLOE-26m (Ultralytics) | AGPL-3.0 |

Research behind the choices: `reports/`.
