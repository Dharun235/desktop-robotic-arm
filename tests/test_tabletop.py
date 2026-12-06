import tempfile
import unittest
from pathlib import Path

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
                      verifier=perception.Verifier(), segmenter=perception.Segmenter())
    return tabletop.TabletopSim(**MODELS, **kwargs)


def teleport(sim, name, xy):
    """Move free body `name` to table position `xy` (relative to the pan axis), at rest."""
    joint = sim.model.joint(sim.model.body(name).jntadr[0])
    adr, dof = joint.qposadr[0], joint.dofadr[0]
    sim.data.qpos[adr:adr + 3] = (*(sim.pan_xy + np.array(xy)), 0.001)
    sim.data.qpos[adr + 3:adr + 7] = (1, 0, 0, 0)
    sim.data.qvel[dof:dof + 6] = 0


def click(sim, name, view=0, lift=0.01):
    """Pixel (row, col) of survey view `view` showing body `name`, `lift` m above its base."""
    point = sim.data.xpos[sim.model.body(name).id] + (0, 0, lift)
    return sim.views[view].camera.project(point)


def at_stage(stage, action):
    """on_stage hook that runs `action` the first time `stage` starts."""
    fired = []

    def hook(name):
        if name == stage and not fired:
            fired.append(name)
            action()

    return hook


class SceneFileTests(unittest.TestCase):
    def write(self, text):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "scene.toml"
        path.write_text(text)
        return path

    def test_default_scene_file_is_the_default_layout(self):
        self.assertEqual(tabletop.load_scene("tabletop"), tabletop.DEFAULT_LAYOUT)
        self.assertEqual(tabletop.DEFAULT_LAYOUT[2].yaw, 0.5)  # optional keys are read

    def test_bad_scene_files_name_the_problem(self):
        entry = '[[object]]\nname = "a"\nasset = "X"\nscale = 1.0\nxy = [0.2, 0.0]\n'
        for text, message in [("", "no [[object]]"),
                              (entry + "colour = 'red'\n", "unknown keys ['colour']"),
                              ('[[object]]\nname = "a"\n', "missing ['asset', 'scale', 'xy']"),
                              (entry + entry, "names repeat")]:
            with self.assertRaisesRegex(ValueError, message.replace("[", r"\[")):
                tabletop.load_scene(self.write(text))
        with self.assertRaisesRegex(FileNotFoundError, "scenes: .*tabletop"):
            tabletop.load_scene("no_such_scene")

    @unittest.skipUnless(HAVE_SCENE, "run `make fetch-resources` first")
    def test_every_scene_in_scenes_builds(self):
        for path in sorted(tabletop.SCENES.glob("*.toml")):
            layout = tabletop.load_scene(path)
            model, _ = tabletop.build_scene(layout)
            for obj in layout:
                self.assertGreaterEqual(model.body(obj.name).id, 0, path.name)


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


@unittest.skipUnless(HAVE_SCENE and HAVE_MODELS, "needs fetched scene and models")
class SegmentTests(unittest.TestCase):
    def test_segments_name_everything_and_typed_words_match_them_first(self):
        sim = make_sim()
        sim.survey()
        sim.segment()
        self.assertEqual(len(sim.objects()), len(tabletop.DEFAULT_LAYOUT))
        lion = sim.find("toy lion", "pick up the toy lion")
        self.assertEqual(sim.found["toy lion"].tried, ("objects already seen",))
        x, y = sim.pan_xy + np.array((0.27, -0.12))
        self.assertLess(np.hypot(lion.x - x, lion.y - y), 0.04)  # 30 mm measured (centroid)
        sim.find("orange saucer", "put it on the orange saucer")  # orange android looks alike
        self.assertNotEqual(sim.found["orange saucer"].tried, ("objects already seen",))

    def test_toy_on_a_dish_is_its_own_segment(self):
        sim = make_sim()
        teleport(sim, "lion", (0.19, 0.16))  # onto the orange saucer
        sim.data.qpos[sim.model.joint(sim.model.body("lion").jntadr[0]).qposadr[0] + 2] = 0.012
        sim.arm.settle(500)
        sim.survey()
        sim.segment()
        kinds = sorted(o.kind for o in sim.objects())
        self.assertEqual(kinds.count("object"), 4)
        self.assertEqual(kinds.count("flat"), 2)


@unittest.skipUnless(HAVE_SCENE and HAVE_MODELS, "needs fetched scene and models")
class ClickTests(unittest.TestCase):
    def test_clicked_object_onto_clicked_dish(self):
        sim = make_sim()
        sim.survey()
        lion, names = sim.select(0, [(*click(sim, "lion"), True)])
        self.assertIn("lion", " ".join(names))  # measured: mountain lion, catamount, carnivore
        dish, _ = sim.select(0, [(*click(sim, "orange_saucer", lift=0.004), True)])
        self.assertEqual(dish.kind, "flat")
        result = sim.command_clicked(lion, dish, None)
        self.assertTrue(result.success and result.sensed and result.attempts == 1, result)

    def test_clicked_object_to_clicked_table_spot(self):
        sim = make_sim()
        sim.survey()
        mario, _ = sim.select(0, [(*click(sim, "mario"), True)])
        goal = np.array([*(sim.pan_xy + (0.20, 0.10)), 0.0])
        self.assertIsNone(sim.spot(0, *click(sim, "bus")))  # not bare table
        spot = sim.spot(0, *sim.views[0].camera.project(goal))
        self.assertLess(np.hypot(*(np.array(spot) - goal[:2])), 0.002)
        result = sim.command_clicked(mario, None, spot)
        self.assertTrue(result.success and result.sensed, result)

    def test_click_on_bare_table_is_not_an_object(self):
        sim = make_sim()
        sim.survey()
        spot = sim.views[0].camera.project(np.array([*(sim.pan_xy + (0.22, -0.02)), 0.0]))
        with self.assertRaisesRegex(ValueError, "can't measure"):
            sim.select(0, [(*spot, True)])
