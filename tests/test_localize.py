import unittest

import numpy as np

from desktop_arm import localize, perception
from desktop_arm.frames import Camera

CAMERA = Camera(50.0, 200, 200, np.array([0.0, 0.0, 0.5]), np.eye(3))  # looks straight down
GREY = (90, 92, 95)


def scene(objects):
    """Synthetic overhead RGB-D: objects are (colour rgb, top m, mask fn(row, col))."""
    rows, cols = np.mgrid[:200, :200]
    rgb = np.empty((200, 200, 3), np.uint8)
    rgb[:] = GREY
    depth = np.full((200, 200), 0.5)
    for color, top, mask in objects:
        inside = mask(rows, cols)
        rgb[inside] = color
        depth[inside] = 0.5 - top
    return rgb, depth


def objects(rgb, depth, ignore=()):
    """Stages 2-3 as `TabletopSim.look` runs them."""
    found = perception.detect(rgb, localize.above_table(depth, CAMERA))
    return localize.localize(found, depth, CAMERA, ignore)


class FrameTests(unittest.TestCase):
    def test_image_centre_projects_below_camera(self):
        depth = np.full((200, 200), 0.5)
        world = CAMERA.to_world(CAMERA.back_project(depth))
        self.assertTrue(np.allclose(world[99:101, 99:101].mean(axis=(0, 1)), 0, atol=1e-9))
        self.assertTrue(np.allclose(world[..., 2], 0))

    def test_pose_translates_and_rotates(self):
        turned = Camera(50.0, 200, 200, np.array([1.0, 2.0, 0.5]),
                        np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]))  # yawed +90 deg
        point = turned.to_world(np.array([0.1, 0.0, -0.5]))
        self.assertTrue(np.allclose(point, [1.0, 2.1, 0.0]))


class LocalizeTests(unittest.TestCase):
    def setUp(self):
        self.rgb, self.depth = scene([
            ((220, 30, 25), 0.03, lambda r, c: (abs(r - 60) < 15) & (abs(c - 60) < 15)),
            ((25, 75, 230), 0.04, lambda r, c: (r - 140) ** 2 + (c - 140) ** 2 < 14 ** 2),
            ((240, 240, 240), 0.003, lambda r, c: (r - 60) ** 2 + (c - 150) ** 2 < 30 ** 2),
        ])

    def test_kinds_and_heights(self):
        found = {o.color: o for o in objects(self.rgb, self.depth)}
        self.assertEqual(found["red"].kind, "block")
        self.assertEqual(found["blue"].kind, "cylinder")
        self.assertEqual(found["white"].kind, "plate")
        self.assertAlmostEqual(found["red"].top, 0.03, places=3)

    def test_positions_follow_image_axes(self):
        found = {o.color: o for o in objects(self.rgb, self.depth)}
        self.assertLess(found["red"].x, 0)  # left of image centre = -x
        self.assertGreater(found["red"].y, 0)  # above image centre = +y
        self.assertGreater(found["blue"].x, 0)
        self.assertLess(found["blue"].y, 0)

    def test_block_on_plate_has_base(self):
        rgb, depth = scene([
            ((240, 240, 240), 0.003, lambda r, c: (r - 100) ** 2 + (c - 100) ** 2 < 40 ** 2),
            ((220, 30, 25), 0.033, lambda r, c: (abs(r - 100) < 12) & (abs(c - 100) < 12)),
        ])
        red = next(o for o in objects(rgb, depth) if o.color == "red")
        self.assertAlmostEqual(red.base, 0.003, places=3)
        self.assertAlmostEqual(red.height, 0.03, places=3)

    def test_ignore_disc_and_high_blobs(self):
        rgb, depth = scene([
            ((220, 30, 25), 0.03, lambda r, c: (abs(r - 100) < 10) & (abs(c - 100) < 10)),
            ((25, 180, 50), 0.2, lambda r, c: (abs(r - 30) < 10) & (abs(c - 30) < 10)),
        ])
        self.assertEqual(objects(rgb, depth, [(0.0, 0.0, 0.05)]), [])

    def test_blob_cut_off_by_image_edge_dropped(self):
        rgb, depth = scene([
            ((220, 30, 25), 0.03, lambda r, c: (abs(r - 100) < 10) & (c < 12)),
        ])
        self.assertEqual(objects(rgb, depth), [])


class MergeViewsTests(unittest.TestCase):
    def test_same_object_in_two_views_kept_once_with_larger_face(self):
        def red(x, pixels):
            return localize.Object3D("red", "block", x, 0.0, 0.03, 0.03, 0.0, pixels)

        left, right = [red(0.200, 300)], [red(0.205, 500), red(0.30, 400)]
        merged = localize.merge_views([left, right])
        self.assertEqual([(o.x, o.pixels) for o in merged], [(0.205, 500), (0.30, 400)])


if __name__ == "__main__":
    unittest.main()
