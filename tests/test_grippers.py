import unittest

from desktop_arm import grippers as gc
from desktop_arm import paraflex

OBJECTS = {obj.name: obj for obj in gc.OBJECTS}
HAVE_MODELS = paraflex.MODEL.exists() and (gc.RESOURCES / "robonine").exists()


class FeasibilityTests(unittest.TestCase):
    def test_paraflex_stroke_rejects_soda_can(self):
        self.assertIn("stroke", gc.feasibility(gc.GRIPPERS["paraflex"], OBJECTS["soda can 66 mm"]))

    def test_robonine_fits_soda_can(self):
        self.assertEqual(gc.feasibility(gc.GRIPPERS["robonine"], OBJECTS["soda can 66 mm"]), "")

    def test_suction_needs_flat_top(self):
        self.assertIn("flat top", gc.feasibility(gc.GRIPPERS["suction"], OBJECTS["chess pawn"]))
        self.assertEqual(gc.feasibility(gc.GRIPPERS["suction"], OBJECTS["card 90x60x3"]), "")

    def test_jaw_ctrl_is_monotonic(self):
        for name in ("paraflex", "robonine"):
            gripper = gc.GRIPPERS[name]
            self.assertLess(gripper.ctrl(0.01), gripper.ctrl(0.04))


@unittest.skipUnless(HAVE_MODELS, "run `make fetch-resources` first")
class PickTests(unittest.TestCase):
    def test_paraflex_pen(self):
        self.assertTrue(gc.run_pick("paraflex", OBJECTS["pen (lying)"]).success)

    def test_robonine_soda_can(self):
        self.assertTrue(gc.run_pick("robonine", OBJECTS["soda can 66 mm"]).success)

    def test_suction_book(self):
        self.assertTrue(gc.run_pick("suction", OBJECTS["book 150x110x20"]).success)


if __name__ == "__main__":
    unittest.main()
