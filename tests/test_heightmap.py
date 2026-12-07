import unittest

import mujoco
import numpy as np

from desktop_arm import heightmap
from desktop_arm.scene import capture

# A 40 mm cube on a table, seen from 0.33 m straight above.
SCENE = """
<mujoco>
  <visual><global offwidth="480" offheight="480"/></visual>
  <worldbody>
    <light pos="0 0 1"/>
    <geom type="plane" size="1 1 0.1"/>
    <geom type="box" size="0.02 0.02 0.02" pos="0.03 0.01 0.02"/>
    <camera name="top" pos="0 0 0.33" fovy="70"/>
  </worldbody>
</mujoco>
"""


class HeightMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = mujoco.MjModel.from_xml_string(SCENE)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        _, cls.depth, cls.camera = capture(model, data, "top", 480)
        cls.none = np.zeros(cls.depth.shape, bool)

    def test_cube_top_and_table(self):
        hmap = heightmap.build([(self.depth, self.camera, self.none)])
        self.assertAlmostEqual(hmap.highest(hmap.disc((0.03, 0.01), 0.01)), 0.04, places=3)
        self.assertLess(hmap.highest(hmap.disc((-0.08, -0.08), 0.03)), 0.001)

    def test_robot_pixels_and_ignored_disc_stay_unseen(self):
        robot = self.none.copy()
        robot[:, :240] = True  # the left half of the image
        hmap = heightmap.build([(self.depth, self.camera, robot)], [(0.03, 0.01, 0.03)])
        self.assertTrue(np.isnan(hmap.heights[hmap.disc((0.03, 0.01), 0.02)]).all())
        self.assertEqual(hmap.highest(hmap.disc((0.03, 0.01), 0.02)), 0.0)

    def test_corridor_covers_the_path_only(self):
        hmap = heightmap.build([(self.depth, self.camera, self.none)])
        self.assertAlmostEqual(hmap.highest(hmap.corridor((-0.1, 0.01), (0.1, 0.01), 0.01)),
                               0.04, places=3)
        self.assertLess(hmap.highest(hmap.corridor((-0.1, -0.1), (0.1, -0.1), 0.01)), 0.001)


if __name__ == "__main__":
    unittest.main()
