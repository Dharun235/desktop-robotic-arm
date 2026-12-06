import unittest

import numpy as np
from huggingface_hub import try_to_load_from_cache

from desktop_arm import language, paraflex, perception, tabletop

HAVE_SCENE = paraflex.MODEL.exists() and tabletop.SCANNED_OBJECTS.exists()
HAVE_MODELS = (perception.MODELS / perception.WEIGHTS).exists() and isinstance(
    try_to_load_from_cache(perception.CHECK_MODEL, "config.json"), str)
MODELS = {}


def make_sim(**kwargs):
    """TabletopSim sharing one loaded language model, detector and checker across tests."""
    if not MODELS:
        MODELS.update(reader=language.TaskReader(), detector=perception.Detector(),
                      verifier=perception.Verifier())
    return tabletop.TabletopSim(**MODELS, **kwargs)


def teleport(sim, name, xy):
    """Move free body `name` to table position `xy` (relative to the pan axis), at rest."""
    joint = sim.model.joint(sim.model.body(name).jntadr[0])
    adr, dof = joint.qposadr[0], joint.dofadr[0]
    sim.data.qpos[adr:adr + 3] = (*(sim.pan_xy + np.array(xy)), 0.001)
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


@unittest.skipUnless(HAVE_SCENE, "run `make fetch-resources` first")
class SurveyTests(unittest.TestCase):
    def test_survey_sees_every_object_within_15mm(self):
        sim = tabletop.TabletopSim(reader=object())  # no command, no models needed
        sim.survey()
        seen = sim.look([])
        self.assertEqual(len(seen), len(tabletop.DEFAULT_LAYOUT))
        for obj in tabletop.DEFAULT_LAYOUT:  # centroid vs mesh origin: lion 10 mm
            x, y = sim.pan_xy + np.array(obj.xy)
            self.assertLess(min(np.hypot(o.x - x, o.y - y) for o in seen), 0.015, obj.name)


@unittest.skipUnless(HAVE_SCENE and HAVE_MODELS, "needs fetched scene and models")
class CommandTests(unittest.TestCase):
    def test_place_in_dish_then_occupied_dish_refused(self):
        sim = make_sim()
        result = sim.command("put the toy lion on the orange saucer")
        self.assertTrue(result.success and result.sensed and result.attempts == 1, result)
        with self.assertRaisesRegex(ValueError, "in the way"):
            sim.plan("put the little plumber figure on the orange saucer")

    def test_two_look_alikes_asks_which(self):
        with self.assertRaisesRegex(ValueError, "which brown saucer"):
            make_sim().plan("pick up the brown saucer")

    def test_absent_object_refused_after_every_prompt(self):
        with self.assertRaisesRegex(ValueError, "can't find the teddy bear"):
            make_sim().plan("pick up the teddy bear")

    def test_pick_and_hold_then_place_it(self):
        sim = make_sim()
        self.assertTrue(sim.command("pick up the little plumber figure").success)
        self.assertTrue(sim.command("put it on the orange saucer").success)

    def test_nudged_before_grasp_corrected_by_wrist_camera(self):
        sim = make_sim()
        # 2 cm, clear of the bus: touching objects merge into one depth blob at the hover pose
        sim.on_stage = at_stage("approach", lambda: teleport(sim, "lion", (0.29, -0.13)))
        result = sim.command("put the toy lion on the orange saucer")
        self.assertTrue(result.success and result.attempts == 1, result)

    def test_knocked_out_while_carrying_retries(self):
        sim = make_sim()
        sim.on_stage = at_stage("carry", lambda: teleport(sim, "lion", (0.27, -0.10)))
        result = sim.command("put the toy lion on the orange saucer")
        self.assertTrue(result.success, result)
        self.assertEqual(result.attempts, 2)
        self.assertIn("dropped", result.notes[0])

    def test_unreachable_object_rejected_after_looking_only(self):
        far = tabletop.SceneObject("lion", "Schleich_Lion_Action_Figure", 0.6, (0.40, 0.0))
        sim = make_sim(layout=(far,))
        with self.assertRaisesRegex(ValueError, "reach"):
            sim.command("pick up the toy lion")
        last_look = tabletop.SURVEY.copy()
        last_look[0] = tabletop.SURVEY_PANS[-1]
        self.assertTrue(np.allclose(last_look, sim.arm.arm_q, atol=0.02))


if __name__ == "__main__":
    unittest.main()
