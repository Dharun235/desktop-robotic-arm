import unittest

import mujoco
import numpy as np

from desktop_arm import stereo
from desktop_arm.scene import capture

# A 40 mm checkered cube on a plain table, seen by downward cameras 30 mm apart.
SCENE = """
<mujoco>
  <visual><global offwidth="960" offheight="960"/></visual>
  <asset>
    <texture name="check" type="2d" builtin="checker" rgb1="0.9 0.2 0.1" rgb2="0.1 0.2 0.9"
             width="64" height="64"/>
    <material name="check" texture="check" texrepeat="4 4"/>
  </asset>
  <worldbody>
    <light pos="0 0 1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.6 0.6 0.6 1"/>
    <geom type="box" size="0.02 0.02 0.02" pos="0.02 0.01 0.02" material="check"/>
    <camera name="a" pos="0 0 0.33" fovy="70"/>
    <camera name="b" pos="0.03 0 0.33" fovy="70"/>
    <camera name="c" pos="-0.03 0 0.33" fovy="70"/>
  </worldbody>
</mujoco>
"""


class StereoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = mujoco.MjModel.from_xml_string(SCENE)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cls.a = capture(model, data, "a", 960)
        cls.b = capture(model, data, "b", 960)
        cls.c = capture(model, data, "c", 960)

    def heights(self, *others):
        """Measured and true heights of camera a's pixels, from pairs with `others`."""
        rgb_a, true_depth, camera_a = self.a
        none = np.zeros(true_depth.shape, bool)
        pictures = [(rgb, camera, none) for rgb, _, camera in (others or (self.b,))]
        depth = stereo.depth_from_views((rgb_a, camera_a, none), pictures)
        world = camera_a.to_world(camera_a.back_project(depth))[..., 2]
        truth = camera_a.to_world(camera_a.back_project(true_depth))[..., 2]
        return world, truth

    def test_plane_depth_matches_table(self):
        _, true_depth, camera = self.a
        table = stereo.plane_depth(camera)
        corner = (5, 5)  # far from the cube
        self.assertAlmostEqual(float(table[corner]), float(true_depth[corner]), places=4)

    def test_cube_top_measured(self):
        world, truth = self.heights()
        top = truth > 0.035
        self.assertLess(np.median(np.abs(world[top] - truth[top])), 0.003)

    def test_table_stays_flat(self):
        world, truth = self.heights()
        table = truth < 0.001
        # the moving highlight on the plain table gives a few false bumps: 4.1 % measured
        self.assertLess(np.mean(world[table] > 0.005), 0.06)


    def test_second_picture_on_the_left(self):
        world, truth = self.heights(self.c)
        top = truth > 0.035
        self.assertLess(np.median(np.abs(world[top] - truth[top])), 0.003)

    def test_two_pairs_agree(self):
        world, truth = self.heights(self.b, self.c)
        top = truth > 0.035
        self.assertLess(np.median(np.abs(world[top] - truth[top])), 0.003)
        self.assertLess(np.mean(world[truth < 0.001] > 0.005), 0.01)

    def test_base_turn_keeps_baseline_ratio(self):
        _, _, camera = self.a
        turn = stereo.base_turn(camera, np.array([-0.2, 0.0]))
        self.assertAlmostEqual(turn * 0.2, stereo.BASELINE_RATIO * 0.33, places=6)


if __name__ == "__main__":
    unittest.main()
