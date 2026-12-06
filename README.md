# Desktop Arm

Tell a simulated robot arm what to do in plain words, and it does it: "put the toy lion on
the orange saucer". SO-101 arm + ParaFlex gripper + one wrist camera, in MuJoCo, on a
laptop. Small pretrained models read the command and find the objects; geometry and
sensor checks do the rest. How: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Install

Python 3.11+, macOS or Linux, `ffmpeg` for videos.

```sh
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make fetch-resources        # arm model + scanned objects; AI models download on first run
```

## Use it

**Web page** (easiest): type a command, or click an object and then where it goes.
**● Record** saves a video of the run to `captures/`.

```sh
python -m desktop_arm.web   # open http://localhost:8000
```

![web page: typing a command, recording it](docs/media/web.gif)

**Terminal**:

```sh
python -m desktop_arm.tabletop "put the toy lion on the orange saucer" "pick up the little plumber figure"
python -m desktop_arm.tabletop                  # prompt; `look` lists what is on the table
python -m desktop_arm.tabletop "..." --record captures/demo.mp4
```

![the two commands above, recorded with --record](docs/media/cli.gif)

**dora-rs dataflow + Rerun viewer** (3D view, cameras, plots):

```sh
make dataflow                                   # terminal 1
python -m desktop_arm.dataflow.say "put the toy lion on the orange saucer"   # terminal 2
```

## Change the table

Scenes are small files in [`scenes/`](scenes/); the format is explained at the top of
[`scenes/tabletop.toml`](scenes/tabletop.toml).

```sh
python -m desktop_arm.tabletop --assets          # objects you can use, with sizes
cp scenes/tabletop.toml scenes/mine.toml         # edit asset, scale, xy
make fetch-resources                             # fetches any new asset
python -m desktop_arm.web --scene mine           # same for tabletop; SCENE=mine make dataflow
```

Any of the 1030 [scanned objects](https://github.com/kevinzakka/mujoco_scanned_objects/tree/main/models)
works.

## Other simulations

```sh
python -m desktop_arm.chess_sim --move e2e4      # one chess move
python -m desktop_arm.grippers                   # ParaFlex vs Robonine vs suction cup
python -m desktop_arm.block_demo --cell b2       # tiny arm, no downloads
```

## Develop

```sh
make lint && make test      # ~3 min; tests needing downloads skip without them
```

Rules for code and PRs: [CLAUDE.md](CLAUDE.md).
