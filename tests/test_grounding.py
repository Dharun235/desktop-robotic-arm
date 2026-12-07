import unittest

import numpy as np

from desktop_arm import grounding, heightmap
from desktop_arm.language import Task
from desktop_arm.localize import Object3D


def seen(label, x, y, top=0.04, width=0.025, length=0.05, kind="object"):
    return Object3D(label, label, kind, x, y, top, width, length, 0.0, 500)


LION = seen("lion", 0.24, -0.07)
BUS = seen("bus", 0.29, 0.03, 0.037, 0.03, 0.09)
SAUCER = seen("saucer", 0.24, 0.15, 0.014, 0.08, 0.08, "flat")
MARIO = seen("mario", 0.30, -0.03, 0.05, 0.02, 0.028)


def table(*objects):
    """Height map of `objects`: boxes (yaw 0: width along x, length along y), dishes round."""
    empty = heightmap.HeightMap(np.zeros((100, 150)), (0.1, -0.3))
    heights = empty.heights.copy()
    x, y = empty.centres().transpose(2, 0, 1)
    for o in objects:
        inside = empty.disc((o.x, o.y), o.size / 2) if o.kind == "flat" else \
            (abs(x - o.x) <= o.width / 2) & (abs(y - o.y) <= o.length / 2)
        heights[inside] = np.maximum(heights[inside], o.top)
    return heightmap.HeightMap(heights, empty.origin)


SCENE = table(LION, BUS, SAUCER, MARIO)


def resolve(task, obj, target=None, scene=SCENE, max_gap=0.038):
    return grounding.resolve(task, obj, target, scene, max_gap)


class ResolveTests(unittest.TestCase):
    def test_on_dish_targets_centre_and_allows_slack(self):
        goal = resolve(Task("lion", "on", "saucer"), LION, SAUCER)
        self.assertEqual(goal.place_xy, (0.24, 0.15))
        self.assertAlmostEqual(goal.support_top, 0.014)

    def test_left_of_offsets_plus_y_by_both_sizes(self):
        goal = resolve(Task("mario", "left", "bus"), MARIO, BUS)
        self.assertAlmostEqual(goal.place_xy[0], 0.29)
        self.assertGreaterEqual(goal.place_xy[1] - 0.03, (0.09 + 0.028) / 2)

    def test_occupied_goal_rejected(self):
        with self.assertRaisesRegex(ValueError, "in the way"):
            resolve(Task("lion", "behind", "mario"), LION, MARIO,
                    table(LION, BUS, SAUCER, MARIO, seen("object", 0.36, -0.03)))

    def test_occupied_dish_rejected(self):
        with self.assertRaisesRegex(ValueError, "in the way"):
            resolve(Task("mario", "on", "saucer"), MARIO, SAUCER,
                    table(LION, BUS, SAUCER, MARIO, seen("object", 0.24, 0.155)))

    def test_dish_floor_and_rim_do_not_block_it(self):
        rim = seen("rim", 0.24, 0.15, 0.013, 0.08, 0.08, "flat")
        goal = resolve(Task("mario", "on", "saucer"), MARIO, SAUCER,
                       table(LION, BUS, rim, MARIO))
        self.assertEqual(goal.place_xy, (0.24, 0.15))

    def test_moving_object_does_not_block_its_own_goal(self):
        goal = resolve(Task("lion", "front"), LION)
        self.assertAlmostEqual(goal.place_xy[0], 0.24 - grounding.OFFSET)

    def test_flat_is_not_graspable(self):
        with self.assertRaisesRegex(ValueError, "flat"):
            resolve(Task("saucer", "on", "lion"), SAUCER, LION)

    def test_too_wide_for_gripper(self):
        with self.assertRaisesRegex(ValueError, "wide"):
            resolve(Task("lion", "on", "saucer"), LION, SAUCER, max_gap=0.02)

    def test_stack_on_narrower_rejected(self):
        with self.assertRaisesRegex(ValueError, "balance"):
            resolve(Task("bus", "on", "mario"), BUS, MARIO)



class PlaceAtTests(unittest.TestCase):
    def test_clicked_dish_is_on_it(self):
        goal = grounding.place_at(LION, SAUCER, None, SCENE, 0.038)
        self.assertEqual(goal.place_xy, (0.24, 0.15))
        self.assertAlmostEqual(goal.support_top, 0.014)

    def test_clicked_table_spot(self):
        goal = grounding.place_at(LION, None, (0.20, 0.0), SCENE, 0.038)
        self.assertEqual((goal.place_xy, goal.support_top), ((0.20, 0.0), 0.0))

    def test_no_destination_asks_where(self):
        with self.assertRaisesRegex(ValueError, "where should the lion go"):
            grounding.place_at(LION, None, None, SCENE, 0.038)

    def test_spot_next_to_an_object_rejected(self):
        with self.assertRaisesRegex(ValueError, "in the way"):
            grounding.place_at(LION, None, (0.29, 0.06), SCENE, 0.038)

    def test_clicked_flat_object_cannot_be_picked(self):
        with self.assertRaisesRegex(ValueError, "flat"):
            grounding.place_at(SAUCER, None, (0.20, 0.0), SCENE, 0.038)


if __name__ == "__main__":
    unittest.main()
