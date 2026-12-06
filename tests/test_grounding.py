import unittest

from desktop_arm import grounding
from desktop_arm.language import Task
from desktop_arm.localize import Object3D


def seen(color, kind, x, y, top=0.03, width=0.03):
    return Object3D(color, kind, x, y, top, width, 0.0, 500)


SCENE = [
    seen("red", "block", 0.24, -0.07),
    seen("blue", "block", 0.29, 0.03, 0.025, 0.025),
    seen("white", "plate", 0.24, 0.15, 0.003, 0.08),
    seen("green", "cylinder", 0.30, -0.03, 0.035, 0.024),
]


def resolve(task, scene=SCENE, max_gap=0.038):
    return grounding.resolve(task, scene, max_gap)


class ResolveTests(unittest.TestCase):
    def test_on_plate_targets_plate_centre(self):
        goal = resolve(Task("place", "red cube", "on", "white plate"))
        self.assertEqual(goal.place_xy, (0.24, 0.15))
        self.assertAlmostEqual(goal.support_top, 0.003)

    def test_left_of_offsets_plus_y(self):
        goal = resolve(Task("place", "red cube", "left", "blue cube"))
        self.assertAlmostEqual(goal.place_xy[0], 0.29)
        self.assertGreater(goal.place_xy[1], 0.03 + 0.05)

    def test_unseen_object_lists_what_is_visible(self):
        with self.assertRaisesRegex(ValueError, "I see: red block"):
            resolve(Task("pick", "purple cube"))

    def test_phrase_without_colour_or_shape_is_unseen(self):
        with self.assertRaisesRegex(ValueError, "don't see the coffee mug"):
            resolve(Task("pick", "coffee mug"))

    def test_colour_only_phrase_matches(self):
        self.assertEqual(resolve(Task("pick", "red one")).obj.color, "red")

    def test_ambiguous_object_rejected(self):
        with self.assertRaisesRegex(ValueError, "which cube"):
            resolve(Task("pick", "cube"))

    def test_occupied_goal_rejected(self):
        with self.assertRaisesRegex(ValueError, "in the way"):
            resolve(Task("place", "blue cube", "behind", "green cylinder"),
                    SCENE + [seen("yellow", "cylinder", 0.36, -0.03)])

    def test_plate_is_not_graspable(self):
        with self.assertRaisesRegex(ValueError, "flat"):
            resolve(Task("pick", "white plate"))

    def test_too_wide_for_gripper(self):
        with self.assertRaisesRegex(ValueError, "wide"):
            resolve(Task("pick", "red cube"), max_gap=0.02)

    def test_stack_on_smaller_rejected(self):
        with self.assertRaisesRegex(ValueError, "balance"):
            resolve(Task("place", "red cube", "on", "blue cube"))


if __name__ == "__main__":
    unittest.main()
