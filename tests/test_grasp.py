import unittest

import numpy as np

from desktop_arm import grasp, paraflex
from desktop_arm.grounding import Goal
from desktop_arm.heightmap import HeightMap
from desktop_arm.localize import Object3D

PIVOT = (0.04, 0.0)
FLAT = HeightMap(np.zeros((100, 150)), (0.1, -0.3))


def goal(width=0.02, length=0.06, top=0.04, place=(0.25, 0.1), support=0.0):
    obj = Object3D("lion", "lion", "object", 0.3, -0.1, top, width, length, 0.0, 500)
    return Goal(obj, place, support, "move the lion")


class PlanTests(unittest.TestCase):
    def test_long_object_is_gripped_across_its_narrow_side_only(self):
        plan = grasp.plan(goal(), FLAT)
        self.assertEqual(len(plan.pick.axes), 2)
        np.testing.assert_allclose(abs(plan.pick.axes[0]), [1, 0, 0])  # yaw 0: width along x
        self.assertAlmostEqual(plan.opening, 0.02 + grasp.JAW_CLEARANCE)

    def test_small_object_may_be_gripped_either_way(self):
        self.assertEqual(len(grasp.plan(goal(0.02, 0.03), FLAT).pick.axes), 4)

    def test_heights_hover_grip_carry_then_place_on_support(self):
        plan = grasp.plan(goal(support=0.006), FLAT)
        grip = paraflex.grip_height(0.04)
        self.assertEqual(plan.pick.heights, (0.04 + grasp.HOVER, grip, plan.carry_z))
        place_z = 0.006 + grip + grasp.PLACE_DROP
        self.assertEqual(plan.place.heights, (plan.carry_z, place_z, place_z + grasp.HOVER))

    def test_carry_clears_what_stands_on_the_path(self):
        heights = FLAT.heights.copy()
        wall = FLAT.corridor((0.3, -0.1), (0.25, 0.1), 0.01) & ~FLAT.disc((0.3, -0.1), 0.05) \
            & ~FLAT.disc((0.25, 0.1), 0.05)
        heights[wall] = 0.08
        plan = grasp.plan(goal(), HeightMap(heights, FLAT.origin))
        self.assertAlmostEqual(plan.carry_z, 0.08 + grasp.CARRY_MARGIN + paraflex.grip_height(0.04))


class PoseTests(unittest.TestCase):
    def test_grip_point_lies_past_tcp_along_the_approach(self):
        spot = grasp.plan(goal(), FLAT).pick
        rows = grasp.poses(spot, PIVOT)
        self.assertEqual(len(rows), len(grasp.TILTS) * len(spot.axes))
        for pose, z in zip(rows[0], spot.heights, strict=True):
            grip = pose[:3, 3] + paraflex.FIN_TIP_PAST_TCP * pose[:3, 2]
            np.testing.assert_allclose(grip, [*spot.xy, z], atol=1e-12)
            np.testing.assert_allclose(pose[:3, 2], [0, 0, -1], atol=1e-12)  # tilt 0: down
            np.testing.assert_allclose(abs(pose[:3, 1]), [1, 0, 0], atol=1e-12)  # jaw travel
            self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.0)

    def test_lean_stays_in_the_arms_plane(self):
        frame = grasp.approach_frame((0.3, 0.1), np.array([1.0, 0, 0]), np.radians(20), PIVOT)
        radial = np.array([0.3 - PIVOT[0], 0.1 - PIVOT[1], 0.0])
        self.assertAlmostEqual(float(np.cross(radial, frame[:, 2])[2]), 0.0)
        self.assertLess(float(frame[:, 2] @ radial), 0.0)  # tips lean back toward the base

    def test_place_keeps_the_held_object_upright(self):
        # a lean grip at one spot, placed at another: only the pan turns, so the lion picked
        # leaned no longer lands tilted with a corner in the table
        place = grasp.Spot((0.33, 0.10), (0.1, 0.02), (np.array([1.0, 0, 0]),))
        held = np.eye(4)
        held[:3, :3] = grasp.approach_frame(
            (0.30, -0.12), np.array([1.0, 0, 0]), np.radians(20), PIVOT)
        held[:2, 3] = (0.30, -0.12)
        (row,) = grasp.poses(place, PIVOT, held)
        turn = row[0][:3, :3] @ held[:3, :3].T
        self.assertAlmostEqual(turn[2, 2], 1.0)  # object stays upright
        radial = np.array([0.33 - PIVOT[0], 0.10 - PIVOT[1], 0.0])
        self.assertAlmostEqual(float(np.cross(radial, row[0][:3, 2])[2]), 0.0)  # reachable lean

    def test_straight_down_grip_places_straight_down(self):
        spot = grasp.plan(goal(), FLAT).place
        rows = grasp.poses(spot, PIVOT, np.diag([1.0, -1.0, -1.0, 1.0]))
        self.assertEqual(len(rows), len(spot.axes))
        for row in rows:
            np.testing.assert_allclose(row[0][:3, 2], [0, 0, -1], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
