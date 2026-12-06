import unittest

from desktop_arm import monitor
from desktop_arm.grounding import Goal
from desktop_arm.localize import Object3D

LION = Object3D("lion", "tiger", "object", 0.20, -0.07, 0.04, 0.02, 0.05, 0.0, 500)
GOAL = Goal(LION, (0.24, 0.15), 0.014, "move the lion on the saucer", 0.015)


def lion(x, y, top, label="lion"):
    return Object3D(label, "tiger", "object", x, y, top, 0.02, 0.05, 0.0, 500)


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
        in_dish = lion(0.25, 0.16, 0.045)  # sank below the rim, 14 mm off centre
        self.assertIs(monitor.find_placed(GOAL, [in_dish]), in_dish)
        self.assertIsNone(monitor.find_placed(GOAL, [lion(0.27, 0.15, 0.045)]))  # too far
        self.assertIsNone(monitor.find_placed(GOAL, [lion(0.24, 0.15, 0.02)]))  # fell over
        self.assertIsNone(monitor.find_placed(GOAL, [lion(0.24, 0.15, 0.045, "bus")]))

    def test_find_target_nearest_with_label(self):
        near, far = lion(0.205, -0.07, 0.04), lion(0.21, -0.06, 0.04)
        self.assertIs(monitor.find_target(LION, [far, near]), near)
        self.assertIsNone(monitor.find_target(LION, [lion(0.30, -0.07, 0.04)]))


if __name__ == "__main__":
    unittest.main()
