import unittest

from desktop_arm import block_demo as demo


class DemoContractTests(unittest.TestCase):
    def test_all_cells_exist(self):
        self.assertEqual(len(demo.CELLS), 9)
        self.assertIn("b2", demo.CELLS)

    def test_home_target_has_six_controls(self):
        target = demo.arm_target(.20, 0.0, .19)
        self.assertEqual(target.shape, (6,))

    def test_unreachable_target_rejected(self):
        with self.assertRaises(ValueError):
            demo.arm_target(1.0, 0.0, .19)

    def test_pad_contact_shape(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(demo.SCENE))
        data = mujoco.MjData(model)
        self.assertEqual(demo.pad_contact(model, data).shape, (2,))


if __name__ == "__main__":
    unittest.main()
