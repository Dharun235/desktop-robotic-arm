import queue
import time
import unittest
from types import SimpleNamespace

import numpy as np
from py_trees.common import Status

from desktop_arm import tasks

GOAL = SimpleNamespace(obj="lion", summary="put the lion on the saucer")


class FakeRobot:
    """Records what the tree asks of it; `fail` names a step that raises ValueError."""

    pans = 2

    def __init__(self, fail: str | None = None):
        self.calls: list[str] = []
        self.said: list[str] = []
        self.jobs: queue.Queue = queue.Queue()
        self.fail = fail

    def _do(self, name: str) -> None:
        self.calls.append(name)
        if name == self.fail:
            raise ValueError(f"no path for {name}")

    def wait_for_sensors(self):
        self._do("sensors")

    def wait_for_chooser(self):
        self._do("chooser")

    def say(self, text):
        self.said.append(text)

    def jaw(self, gap):
        self._do(f"jaw {gap}")

    def survey_pan(self, index):
        self._do(f"pan {index}")
        return index

    def send_survey(self, pictures):
        self._do(f"send {pictures}")

    def park(self):
        self._do("park")

    def next_job(self):
        try:
            return self.jobs.get_nowait()
        except queue.Empty:
            return None

    def choose(self, kind, value):
        self._do(f"choose {kind}")
        return None if kind == "click" else GOAL

    def prepare(self, goal):
        self._do("prepare")
        return [np.full(5, i) for i in range(3)], [np.full(5, 10 + i) for i in range(3)], 0.03

    def move(self, joints, stage):
        self._do(f"{stage} {joints[0]:.0f}")

    def attach(self, obj, holding):
        self._do(f"attach {holding}")

    def release(self):
        self._do("release")


def run(robot: FakeRobot, until, seconds: float = 5.0) -> None:
    """Tick the tree until `until()` or fail the test after `seconds`."""
    tree = tasks.build(robot, tasks.Memory())
    end = time.monotonic() + seconds
    while not until():
        if time.monotonic() > end:
            raise AssertionError(f"stuck after {robot.calls}")
        tree.tick_once()
        time.sleep(0.001)
    tree.stop(Status.INVALID)


SURVEY = ["jaw 0.0", "pan 0", "pan 1", "send [0, 1]", "park"]
CARRY = ["prepare", "jaw 0.03", "approach 0", "descend 1", "jaw 0.0", "attach True", "lift 2",
         "carry 10", "place 11", "release", "attach False", "retreat 12"]


class TreeTests(unittest.TestCase):
    def test_start_waits_then_surveys_once(self):
        robot = FakeRobot()
        run(robot, lambda: "park" in robot.calls)
        self.assertEqual(robot.calls, ["sensors", "chooser", *SURVEY])

    def test_command_is_chosen_carried_out_and_followed_by_a_survey(self):
        robot = FakeRobot()
        robot.jobs.put(("say", "put the lion on the saucer"))
        run(robot, lambda: robot.calls.count("park") == 2)
        self.assertEqual(robot.calls, ["sensors", "chooser", *SURVEY, "choose say", *CARRY,
                                       *SURVEY])
        self.assertIn("done: put the lion on the saucer", robot.said)

    def test_a_picking_click_moves_nothing_and_the_next_job_runs(self):
        robot = FakeRobot()
        robot.jobs.put(("click", (0.3, 0.1)))
        robot.jobs.put(("say", "put the lion on the saucer"))
        run(robot, lambda: "prepare" in robot.calls)
        start = len(SURVEY) + 2
        self.assertEqual(robot.calls[start:start + 3], ["choose click", "choose say", "prepare"])

    def test_a_refusal_is_reported_and_the_next_job_still_runs(self):
        robot = FakeRobot(fail="descend 1")
        robot.jobs.put(("say", "first"))
        robot.jobs.put(("say", "second"))
        run(robot, lambda: robot.calls.count("descend 1") == 2 and len(robot.said) >= 3)
        self.assertNotIn("lift 2", robot.calls)
        self.assertEqual(robot.said.count("cannot: no path for descend 1"), 2)


if __name__ == "__main__":
    unittest.main()
