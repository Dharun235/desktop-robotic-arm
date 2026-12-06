import unittest

from desktop_arm import monitor
from desktop_arm.grounding import Goal
from desktop_arm.localize import Object3D

RED = Object3D("red", "block", 0.20, -0.07, 0.03, 0.03, 0.0, 500)
GOAL = Goal(RED, (0.24, 0.15), 0.003, "move the red block on the white plate")


class MonitorTests(unittest.TestCase):
    def test_holding_threshold(self):
        self.assertTrue(monitor.holding(-0.17))
        self.assertFalse(monitor.holding(-0.02))

    def test_drop_needs_sustained_low_load(self):
        loads = iter([0.17] * 10 + [0.0] * (monitor.DROP_STEPS - 1) + [0.17] * 10)
        check = monitor.drop_watch(lambda: next(loads))
        for _ in range(10 + monitor.DROP_STEPS - 1 + 10):
            check()  # a short dip does not count
        check = monitor.drop_watch(lambda: 0.0)
        with self.assertRaises(monitor.GraspLost):
            for _ in range(monitor.DROP_STEPS):
                check()

    def test_find_placed(self):
        on_plate = Object3D("red", "block", 0.245, 0.152, 0.033, 0.03, 0.0, 500, base=0.003)
        self.assertIs(monitor.find_placed(GOAL, [on_plate]), on_plate)
        missed = Object3D("red", "block", 0.27, 0.15, 0.033, 0.03, 0.0, 500)
        self.assertIsNone(monitor.find_placed(GOAL, [missed]))
        tipped = Object3D("red", "block", 0.24, 0.15, 0.018, 0.04, 0.0, 500)
        self.assertIsNone(monitor.find_placed(GOAL, [tipped]))


if __name__ == "__main__":
    unittest.main()
