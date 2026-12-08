"""The arm's behaviour tree: start, survey, then serve one job at a time.

Every step from start-up to the end of a job is one node of a py_trees tree, so its state
(RUNNING, SUCCESS, FAILURE) can be watched live: arm_node ticks it and publishes it on
/tree. No ROS here: the robot is anything with the methods `build` calls (arm_node's
`Worker`, a fake in the tests).

    arm
    ├── start once
    │   └── start: wait for the sensors, wait for the chooser, survey
    └── job: wait for a job, then handle it or report why not
        └── handle: choose, then carry out (unless a click only picked the object):
            prepare, open, approach, descend, close, attach, lift, carry, place,
            release, detach, retreat, survey
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import py_trees
from py_trees.common import OneShotPolicy, Status

log = logging.getLogger(__name__)


@dataclass
class Memory:
    """What steps hand to later steps (the tree's blackboard)."""

    job: tuple | None = None  # ("say", text) or ("click", point)
    goal: object | None = None  # grounding.Goal once chosen; None after a picking click
    pictures: list = field(default_factory=list)  # survey pictures, per pan
    pick: list[np.ndarray] = field(default_factory=list)  # arm joints: approach, grip, lift
    place: list[np.ndarray] = field(default_factory=list)  # arm joints: carry, place, retreat
    opening: float = 0.0  # m between the fin tips before the grip
    error: Exception | None = None  # why the last step failed


class Step(py_trees.behaviour.Behaviour):
    """Runs `action()` on its own thread: RUNNING until it returns, FAILURE if it raises.

    Motions and chooser calls take seconds; on a thread they do not stall the tick.
    """

    def __init__(self, name: str, action: Callable[[], object], memory: Memory):
        super().__init__(name)
        self.action, self.memory = action, memory
        self.thread: threading.Thread | None = None
        self.error: Exception | None = None

    def initialise(self) -> None:
        """Start the action."""
        self.error = None
        self.thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.action()
        except Exception as error:  # reported by the tree, not lost on the thread
            self.error = error

    def update(self) -> Status:
        """RUNNING while the action runs, then SUCCESS or FAILURE (the error in memory)."""
        if self.thread.is_alive():
            return Status.RUNNING
        if self.error is not None:
            self.memory.error = self.error
            self.feedback_message = str(self.error)
            return Status.FAILURE
        return Status.SUCCESS


class Wait(py_trees.behaviour.Behaviour):
    """RUNNING until `ready()` is true; `ready` must answer at once (it runs in the tick)."""

    def __init__(self, name: str, ready: Callable[[], bool]):
        super().__init__(name)
        self.ready = ready

    def update(self) -> Status:
        """SUCCESS once ready."""
        return Status.SUCCESS if self.ready() else Status.RUNNING


class Check(py_trees.behaviour.Behaviour):
    """SUCCESS if `test()` is true, else FAILURE; answers at once."""

    def __init__(self, name: str, test: Callable[[], bool]):
        super().__init__(name)
        self.test = test

    def update(self) -> Status:
        """SUCCESS or FAILURE."""
        return Status.SUCCESS if self.test() else Status.FAILURE


def sequence(name: str, children: list) -> py_trees.composites.Sequence:
    """Children one after another, resuming where it was on the next tick."""
    return py_trees.composites.Sequence(name, memory=True, children=children)


def build(robot, memory: Memory) -> py_trees.behaviour.Behaviour:
    """The whole tree for `robot`; `memory` is shared by its steps."""
    start = sequence("start", [
        Step("wait for the sensors", robot.wait_for_sensors, memory),
        Step("wait for the chooser", robot.wait_for_chooser, memory),
        survey(robot, memory),
    ])
    handle = sequence("handle", [
        Step("choose", lambda: _choose(robot, memory), memory),
        py_trees.composites.Selector("carry out unless only picked", memory=True, children=[
            Check("only picked", lambda: memory.goal is None),
            carry_out(robot, memory),
        ]),
    ])
    job = sequence("job", [
        Wait("wait for a job", lambda: _next_job(robot, memory)),
        py_trees.composites.Selector("handle or report", memory=True, children=[
            handle,
            Step("report why not", lambda: _report(robot, memory), memory),
        ]),
    ])
    return py_trees.composites.Sequence("arm", memory=False, children=[
        py_trees.decorators.OneShot("start once", start, OneShotPolicy.ON_SUCCESSFUL_COMPLETION),
        job,
    ])


def survey(robot, memory: Memory) -> py_trees.behaviour.Behaviour:
    """Close the jaw, take the pictures at every pan, send them to the chooser, park."""

    def begin():
        memory.pictures = []
        robot.say("surveying the table")
        robot.jaw(0.0)  # closed: the fins stay compact and out of view

    pans = [Step(f"pan {index + 1} of {robot.pans}",
                 lambda index=index: memory.pictures.append(robot.survey_pan(index)), memory)
            for index in range(robot.pans)]
    return sequence("survey", [
        Step("close the jaw", begin, memory),
        *pans,
        Step("find the objects", lambda: robot.send_survey(memory.pictures), memory),
        Step("park", robot.park, memory),
    ])


def carry_out(robot, memory: Memory) -> py_trees.behaviour.Behaviour:
    """Solve every pose first (refuse before moving), then pick, carry, place, survey."""

    def prepare():
        memory.pick, memory.place, memory.opening = robot.prepare(memory.goal)

    def done():
        robot.say(f"done: {memory.goal.summary}")

    def move(name: str, poses: str, index: int) -> Step:
        return Step(name, lambda: robot.move(getattr(memory, poses)[index], name), memory)

    return sequence("carry out", [
        Step("prepare", prepare, memory),
        Step("open", lambda: robot.jaw(memory.opening), memory),
        move("approach", "pick", 0),
        move("descend", "pick", 1),
        Step("close", lambda: robot.jaw(0.0), memory),
        Step("attach", lambda: robot.attach(memory.goal.obj, True), memory),
        move("lift", "pick", 2),
        move("carry", "place", 0),
        move("place", "place", 1),
        Step("release", robot.release, memory),
        Step("detach", lambda: robot.attach(memory.goal.obj, False), memory),
        move("retreat", "place", 2),
        Step("done", done, memory),
        survey(robot, memory),  # the table changed
    ])


def _next_job(robot, memory: Memory) -> bool:
    """Take the next job if there is one; a new job starts with a clean memory."""
    job = robot.next_job()
    if job is None:
        return False
    memory.job, memory.goal, memory.error = job, None, None
    return True


def _choose(robot, memory: Memory) -> None:
    memory.goal = robot.choose(*memory.job)


def _report(robot, memory: Memory) -> None:
    """Say why the job stopped: a refusal (ValueError) or a bug."""
    error = memory.error
    if isinstance(error, ValueError):
        robot.say(f"cannot: {error}")
        log.warning("refused: %s", error)
    else:
        robot.say(f"error: {error!r}")
        log.error("failed", exc_info=error)
