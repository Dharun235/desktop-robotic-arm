"""Dataflow node `arm`: the simulated SO-101 + ParaFlex tabletop and the whole pipeline.

Transport only: `tabletop.TabletopSim` does the work; this node turns its hooks into dora
outputs (`messages` lists them) and its inputs into commands.

Inputs: `command` (a typed command, or "look": survey and name what is on the table) and
`tick` (a timer: publish the idle state for late joiners). Commands run one at a time in
the order they arrive. While one runs, joints and the full state go out at JOINT_HZ and the
wrist image at IMAGE_HZ of simulated time, paced to the wall clock (env `REALTIME=0` runs
as fast as possible). Env `SCENE` picks the table (`scenes/<name>.toml`, default tabletop).
Every run writes `logs/dora-<time>.log`; Python logging also reaches `dora logs`.

    dora run dataflow/tabletop.yml      # starts this node with the viewer
"""

import logging
import os
from time import monotonic, sleep

import mujoco
import numpy as np
import pyarrow as pa
from dora import Node

from desktop_arm import paraflex, runlog
from desktop_arm.dataflow import messages
from desktop_arm.frames import Camera
from desktop_arm.sim import SO101_JOINTS
from desktop_arm.tabletop import DEFAULT_SCENE, CommandResult, TabletopSim, load_scene

log = logging.getLogger(__name__)
JOINT_HZ = 25.0  # joints and qpos while moving, simulated time
IMAGE_HZ = 5.0  # wrist image while moving: 320 x 240 renders cost about 2 ms each
WRIST_SIZE = (240, 320)  # height, width


class Arm:
    """Owns one `TabletopSim` and publishes what it does on `node`."""

    def __init__(self, node: Node, sim: TabletopSim, realtime: bool = True):
        self.node, self.sim, self.realtime = node, sim, realtime
        self.renderer = mujoco.Renderer(sim.model, *WRIST_SIZE)
        self.wrist = sim.model.camera("wrist_cam").id
        self.jaw = int(sim.model.joint(int(sim.model.actuator(paraflex.ACTUATOR).trnid[0]))
                       .qposadr[0])
        self._last_joints = self._last_image = -np.inf
        self._wall_start = self._sim_start = 0.0
        sim.arm.on_step = self._on_step
        sim.on_stage = self._on_stage

    def run(self) -> None:
        """Handle events until the dataflow stops."""
        self.publish_state()
        for event in self.node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            if event["id"] == "command":
                self.command(event["value"][0].as_py())
            elif event["id"] == "tick":
                self.publish_state()

    def command(self, text: str) -> None:
        """Run one command and publish its result (a refusal is a result with ok=False)."""
        self._wall_start, self._sim_start = monotonic(), self.sim.data.time
        try:
            if text.strip() == "look":
                self._look()
                found = self.sim.objects()
                result = dict(ok=True, summary=f"{len(found)} things on the table: " + ", ".join(
                    obj.label for obj in found), error_mm=0.0, attempts=1, notes=[])
            else:
                result = _result(self.sim.command(text))
        except ValueError as error:
            result = dict(ok=False, summary=f"refused: {error}", error_mm=0.0, attempts=0,
                          notes=[])
        if self.sim.held is None and not self.sim.segments and self.sim.views:
            self.sim.segment()  # name what the after-placing check saw
            self._publish_survey()
        self.publish_state()
        self._send("result", messages.record(command=text, **result))

    def publish_state(self) -> None:
        """Joints, full state and the wrist image as they are now."""
        self._publish_joints()
        self._publish_wrist()

    def _look(self) -> None:
        """Survey (unless holding something) and name what stands on the table."""
        self._on_stage("look")
        if self.sim.held is None:
            self.sim.survey()
        self.sim.segment()
        self._publish_survey()

    def _on_stage(self, stage: str) -> None:
        """Stage hook: forward the stage; publish what the finished stages decided."""
        self._send("stage", messages.text(stage))
        if stage == "measure":  # survey, segments and finds are done
            self._publish_survey()
        elif stage == "plan" and self.sim.goal is not None:
            goal = self.sim.goal
            x, y = goal.place_xy if goal.place_xy is not None else (np.nan, np.nan)
            self._send("measured", messages.objects(self.sim.seen))
            self._send("goal", messages.record(summary=goal.summary, label=goal.obj.label,
                                               x=float(x), y=float(y),
                                               support_top=float(goal.support_top)))

    def _on_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Physics-step hook: publish at the configured simulated-time rates, pace to wall."""
        if data.time - self._last_joints >= 1 / JOINT_HZ:
            self._last_joints = data.time
            self._publish_joints()
            if self.realtime:
                lag = (data.time - self._sim_start) - (monotonic() - self._wall_start)
                if lag > 0:
                    sleep(lag)
        if data.time - self._last_image >= 1 / IMAGE_HZ:
            self._last_image = data.time
            self._publish_wrist()

    def _publish_joints(self) -> None:
        data = self.sim.data
        joints = np.append(self.sim.arm.arm_q, data.qpos[self.jaw]).astype(np.float32)
        self._send("joints", pa.array(joints),
                   grip_load=float(data.actuator_force[self.sim.arm.tool]))
        self._send("qpos", pa.array(data.qpos))

    def _publish_wrist(self) -> None:
        model, data = self.sim.model, self.sim.data
        self.renderer.update_scene(data, camera="wrist_cam")
        camera = Camera(float(model.cam_fovy[self.wrist]), *WRIST_SIZE,
                        data.cam_xpos[self.wrist].copy(),
                        data.cam_xmat[self.wrist].reshape(3, 3).copy())
        self._send("wrist_image", *messages.image(self.renderer.render(), camera))

    def _publish_survey(self) -> None:
        """The survey images and the named segments found in them."""
        for index, view in enumerate(self.sim.views):
            value, metadata = messages.image(view.rgb, view.camera)
            self._send("survey_image", value, **metadata, view=index)
        segments = self.sim.segments
        boxes = [[int(v) for v in (*s.pixels.min(axis=0), *s.pixels.max(axis=0))]
                 for s in segments]
        self._send("segments", messages.objects([s.obj for s in segments],
                                                view=[s.view for s in segments],
                                                names=[list(s.names) for s in segments],
                                                box=boxes))  # row0, col0, row1, col1
        self._send("table", messages.objects(self.sim.objects()))

    def _send(self, output: str, value: object, metadata: dict | None = None,
              **extra: object) -> None:
        """Send `output` stamped with the simulated time."""
        self.node.send_output(output, value, {**(metadata or {}), **extra,
                                              "sim_time": float(self.sim.data.time)})


def _result(outcome: CommandResult) -> dict:
    """The fields of a `result` message for a command that ran."""
    return dict(ok=outcome.success and outcome.sensed, summary=outcome.summary,
                error_mm=float(outcome.error_mm), attempts=outcome.attempts,
                notes=list(outcome.notes))


def main() -> int:
    """Load the models (about 25 s), then serve commands until the dataflow stops."""
    path = runlog.start("dora")
    node = Node()
    log.info("log file %s; loading models", path)
    sim = TabletopSim(load_scene(os.environ.get("SCENE", DEFAULT_SCENE)))
    sim.load_models()
    log.info("ready for commands on input 'command' (joints: %s + jaw)", ", ".join(SO101_JOINTS))
    Arm(node, sim, realtime=os.environ.get("REALTIME", "1") != "0").run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
