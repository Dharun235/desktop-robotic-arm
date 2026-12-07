import unittest

import numpy as np

from desktop_arm import localize
from desktop_arm.frames import Camera
from desktop_arm.perception import Detection2D

CAMERA = Camera(50.0, 200, 200, np.array([0.0, 0.0, 0.5]), np.eye(3))  # looks straight down


def scene(objects):
    """Synthetic overhead depth: objects are (top m, mask fn(row, col)); returns depth, masks."""
    rows, cols = np.mgrid[:200, :200]
    depth = np.full((200, 200), 0.5)
    masks = []
    for top, mask in objects:
        inside = mask(rows, cols)
        depth[inside] = 0.5 - top
        masks.append(np.argwhere(inside))
    return depth, masks


def measure(label, pixels, depth, ignore=()):
    return localize.localize(Detection2D(label, pixels, 0.9, label), depth, CAMERA, ignore)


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

    def test_project_inverts_back_project(self):
        depth = np.full((200, 200), 0.5)
        world = CAMERA.to_world(CAMERA.back_project(depth))
        for row, col in ((0, 0), (37, 151), (199, 199)):
            self.assertEqual(CAMERA.project(world[row, col]), (row, col))
        self.assertIsNone(CAMERA.project(np.array([1.0, 0.0, 0.0])))  # outside the image
        self.assertIsNone(CAMERA.project(np.array([0.0, 0.0, 1.0])))  # behind the camera


class LocalizeTests(unittest.TestCase):
    def setUp(self):
        self.depth, (self.bar, self.dish) = scene([
            (0.03, lambda r, c: (abs(r - 60) < 8) & (abs(c - 60) < 30)),  # 16 x 60 px bar
            (0.01, lambda r, c: (r - 140) ** 2 + (c - 140) ** 2 < 30 ** 2),
        ])
        self.mpp = CAMERA.metres_per_pixel(0.47)

    def test_footprint_along_principal_axes(self):
        bar = measure("toy bus", self.bar, self.depth)
        self.assertEqual((bar.label, bar.prompt, bar.kind), ("toy bus", "toy bus", "object"))
        self.assertAlmostEqual(bar.top, 0.03, places=3)
        self.assertAlmostEqual(bar.width, 15 * self.mpp, delta=2 * self.mpp)
        self.assertAlmostEqual(bar.length, 59 * self.mpp, delta=3 * self.mpp)
        self.assertAlmostEqual(abs(np.sin(bar.yaw)), 1.0, places=2)  # closes across rows

    def test_positions_follow_image_axes(self):
        bar = measure("bar", self.bar, self.depth)
        dish = measure("dish", self.dish, self.depth)
        self.assertLess(bar.x, 0)  # left of image centre = -x
        self.assertGreater(bar.y, 0)  # above image centre = +y
        self.assertGreater(dish.x, 0)
        self.assertLess(dish.y, 0)

    def test_low_object_is_flat(self):
        self.assertEqual(measure("dish", self.dish, self.depth).kind, "flat")

    def test_dish_with_toy_in_it_stays_flat(self):
        depth, (dish, _) = scene([
            (0.01, lambda r, c: (r - 100) ** 2 + (c - 100) ** 2 < 40 ** 2),
            (0.04, lambda r, c: (abs(r - 100) < 8) & (abs(c - 100) < 8)),
        ])
        found = measure("saucer", dish, depth)
        self.assertEqual(found.kind, "flat")
        self.assertAlmostEqual(found.top, 0.01, places=3)

    def test_unmeasured_inside_mask_takes_nearest_height(self):
        # a 40 px box 30 mm tall whose plain middle stereo left at table depth
        box = lambda r, c: (abs(r - 100) < 20) & (abs(c - 100) < 20)  # noqa: E731
        whole, (pixels,) = scene([(0.03, box)])
        gappy = whole.copy()
        gappy[88:112, 88:112] = 0.5
        full, holed = measure("box", pixels, whole), measure("box", pixels, gappy)
        self.assertAlmostEqual(holed.top, full.top, places=3)
        self.assertAlmostEqual(holed.width, full.width, places=3)
        self.assertEqual(holed.pixels, full.pixels)

    def test_ignore_disc_high_blob_and_image_edge(self):
        depth, (centre, high, edge) = scene([
            (0.03, lambda r, c: (abs(r - 100) < 10) & (abs(c - 100) < 10)),
            (0.2, lambda r, c: (abs(r - 30) < 10) & (abs(c - 30) < 10)),
            (0.03, lambda r, c: (abs(r - 160) < 10) & (c < 12)),
        ])
        self.assertIsNone(measure("a", centre, depth, [(0.0, 0.0, 0.05)]))
        self.assertIsNone(measure("b", high, depth))
        self.assertIsNone(measure("c", edge, depth))


class MergeViewsTests(unittest.TestCase):
    def test_same_object_in_two_views_kept_once_with_more_pixels(self):
        def lion(x, pixels):
            return localize.Object3D("lion", "tiger", "object", x, 0.0, 0.04, 0.02, 0.05, 0.0,
                                     pixels)

        merged = localize.merge_views([[lion(0.200, 300)], [lion(0.205, 500), lion(0.30, 400)]])
        self.assertEqual([(o.x, o.pixels) for o in merged], [(0.205, 500), (0.30, 400)])


if __name__ == "__main__":
    unittest.main()
