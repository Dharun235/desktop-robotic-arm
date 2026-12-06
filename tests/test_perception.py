import unittest

import numpy as np

from desktop_arm import perception


class ColorTests(unittest.TestCase):
    def test_primary_colours(self):
        rgb = np.array([[[220, 30, 25], [25, 180, 50], [25, 75, 230], [240, 240, 240],
                         [90, 92, 95]]], np.uint8)
        names = [perception.COLORS[i] if i >= 0 else None
                 for i in perception.color_classes(rgb)[0]]
        self.assertEqual(names, ["red", "green", "blue", "white", None])


class DetectTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((50, 50, 3), (90, 92, 95), np.uint8)
        self.rgb[5:20, 5:20] = (220, 30, 25)
        self.rgb[30:45, 30:45] = (25, 75, 230)

    def test_one_detection_per_coloured_blob(self):
        found = perception.detect(self.rgb)
        self.assertEqual(sorted(d.label for d in found), ["blue", "red"])
        self.assertEqual(len(next(d for d in found if d.label == "red").pixels), 15 * 15)

    def test_foreground_mask_limits_search(self):
        foreground = np.zeros((50, 50), bool)
        foreground[30:45, 30:45] = True
        self.assertEqual([d.label for d in perception.detect(self.rgb, foreground)], ["blue"])

    def test_small_blobs_dropped(self):
        self.rgb[0:3, 47:50] = (25, 180, 50)
        self.assertNotIn("green", [d.label for d in perception.detect(self.rgb)])

    def test_components_split_touching_diagonals(self):
        mask = np.zeros((4, 4), bool)
        mask[0, 0] = mask[1, 1] = True
        self.assertEqual(len(perception.components(mask)), 2)


if __name__ == "__main__":
    unittest.main()
