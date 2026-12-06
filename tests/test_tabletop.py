import unittest

import numpy as np

from desktop_arm import language, paraflex, tabletop

READER = None


def make_sim(**kwargs):
    """TabletopSim sharing one loaded language model across tests."""
    global READER
    READER = READER or language.TaskReader()
    return tabletop.TabletopSim(reader=READER, **kwargs)


def teleport(sim, name, xy):
    """Move free body `name` to table position `xy` (relative to the pan axis), at rest."""
    joint = sim.model.joint(sim.model.body(name).jntadr[0])
    adr, dof = joint.qposadr[0], joint.dofadr[0]
    sim.data.qpos[adr:adr + 3] = (*(sim.pan_xy + np.array(xy)), 0.0155)
    sim.data.qpos[adr + 3:adr + 7] = (1, 0, 0, 0)
    sim.data.qvel[dof:dof + 6] = 0


def at_stage(stage, action):
    """on_stage hook that runs `action` the first time `stage` starts."""
    fired = []

    def hook(name):
        if name == stage and not fired:
            fired.append(name)
            action()

    return hook


@unittest.skipUnless(paraflex.MODEL.exists(), "run `make fetch-resources` first")
class TabletopTests(unittest.TestCase):
    def test_camera_sees_layout_within_2mm(self):
        sim = make_sim()
        found = {d.color: d for d in sim.look()}
        self.assertEqual(len(found), len(tabletop.DEFAULT_LAYOUT))
        for obj in tabletop.DEFAULT_LAYOUT:
            expected = sim.pan_xy + np.array(obj.xy)
            seen = found[obj.color]
            self.assertLess(np.hypot(seen.x - expected[0], seen.y - expected[1]), 0.002)

    def test_place_on_plate_then_stack(self):
        sim = make_sim()
        first = sim.command("put the red cube on the white plate")
        self.assertTrue(first.success and first.sensed and first.attempts == 1, first)
        result = sim.command("stack the blue cube on top of the red cube")
        self.assertTrue(result.success and result.sensed, result)

    def test_pick_and_hold_then_place_it(self):
        sim = make_sim()
        self.assertTrue(sim.command("pick up the yellow cylinder").success)
        with self.assertRaisesRegex(ValueError, "holding"):
            sim.plan("put the red cube on the white plate")
        self.assertTrue(sim.command("put it on the purple plate").success)

    def test_nudged_before_grasp_corrected_by_wrist_camera(self):
        sim = make_sim()
        sim.on_stage = at_stage("approach", lambda: teleport(sim, "red_cube", (0.20, -0.04)))
        result = sim.command("put the red cube on the white plate")
        self.assertTrue(result.success and result.attempts == 1, result)

    def test_knocked_out_while_carrying_retries(self):
        sim = make_sim()
        sim.on_stage = at_stage("carry", lambda: teleport(sim, "red_cube", (0.22, -0.10)))
        result = sim.command("put the red cube on the white plate")
        self.assertTrue(result.success, result)
        self.assertEqual(result.attempts, 2)
        self.assertIn("dropped", result.notes[0])

    def test_unreachable_object_rejected_after_looking_only(self):
        far = tabletop.SceneObject("red_cube", "red", "box", (0.015,) * 3, (0.40, 0.0))
        sim = make_sim(layout=(far,))
        with self.assertRaisesRegex(ValueError, "reach"):
            sim.command("pick up the red cube")
        last_look = tabletop.SURVEY.copy()
        last_look[0] = tabletop.SURVEY_PANS[-1]
        self.assertTrue(np.allclose(last_look, sim.arm.arm_q, atol=0.02))


if __name__ == "__main__":
    unittest.main()
