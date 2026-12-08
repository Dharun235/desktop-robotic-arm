# Desktop Arm

Say what to move and where, or click it, and a simulated robot arm picks it up and puts it
there: "put the toy lion on the orange saucer". SO-101 arm + ParaFlex gripper + one wrist
camera, simulated in MuJoCo, driven by MoveIt 2 through ros2_control, watched in Foxglove.
Small pretrained models read the command and find the objects; stereo from the moving camera
measures them. How: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

![Demo: start the sim, type "put the toy lion on the orange saucer" in Foxglove, the arm picks
and places it, then surveys the table again (sped up)](docs/media/demo.gif)

## Install

Python 3.11+ on this computer for the models, and Docker for the ROS side only (on a Mac:
Colima, 6 CPUs and 4 GB RAM).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
make fetch-resources        # arm model + scanned objects; AI models download on first run
make image                  # ROS 2 Jazzy, MoveIt 2, mujoco_ros2_control, Foxglove bridge
```

## Use it

```sh
make chooser                # on this computer: the models, on the GPU where there is one
make sim                    # in Docker, another terminal: SCENE=animals make sim for another table
```

The choosing (reading the command, finding and measuring the objects) runs natively in
`make chooser`, a local HTTP API on 127.0.0.1:8766; the ROS node in Docker calls it and only
moves the arm.

Open [Foxglove](https://app.foxglove.dev), connect to `ws://localhost:8765` and import the
layout [`ros/foxglove_layout.json`](ros/foxglove_layout.json): the arm and the table scan in
3D, the survey views with the chosen objects marked, the wrist camera, a box to type the
command in, and the status lines. Or click: in the 3D panel, **Publish point** on an object,
then on a dish or a bare spot.

| Topic | What |
| --- | --- |
| `/command` | in: what to move and where (`std_msgs/String`) |
| `/clicked_point` | in: the object, then where it goes (`geometry_msgs/PointStamped`) |
| `/status` | each step: reading, plan, each move, done, survey, or why not |
| `/survey/image` | the three survey views, own pixels darkened, chosen masks tinted |
| `/scan` | the survey's stereo points in colour |
| `/objects` | chosen objects, goal spot, obstacle columns, planned gripper poses |
| `/tree` | the behaviour tree, each step running, done or failed |
| `/wrist_cam/image_raw`, `/joint_states`, `/tf` | camera and joints, from the simulator |
| `/mujoco_camera_plugin/side/color` | a fixed side view to watch (the arm never uses it) |

`/status`, `/tree`, `/survey/image`, `/scan` and `/objects` keep their last message for late
subscribers: `ros2 topic echo --qos-durability transient_local /status`.

Every decision is also written to `logs/arm-<time>.log` and `logs/chooser-<time>.log`.

## Change the table

Scenes are small files in [`scenes/`](scenes/); the format is explained at the top of
[`scenes/tabletop.toml`](scenes/tabletop.toml). Any of the 1030
[scanned objects](https://github.com/kevinzakka/mujoco_scanned_objects/tree/main/models) works.

```sh
python -m desktop_arm.scene --assets            # objects you can use, with sizes
cp scenes/tabletop.toml scenes/mine.toml        # edit asset, scale, xy
make fetch-resources                            # fetches any new asset
SCENE=mine make sim
```

## Develop

```sh
make lint && make test      # tests run in the image; those needing downloads skip without
```

Rules for code and PRs: [CLAUDE.md](CLAUDE.md).
