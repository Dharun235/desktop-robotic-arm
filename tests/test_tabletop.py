import unittest

import mujoco
import numpy as np
from huggingface_hub import try_to_load_from_cache

from desktop_arm import language, paraflex, perception, scene, stereo, tabletop

HAVE_SCENE = paraflex.MODEL.exists() and scene.SCANNED_OBJECTS.exists()
HAVE_MODELS = (perception.MODELS / perception.WEIGHTS).exists() and isinstance(
    try_to_load_from_cache(perception.CHECK_MODEL, "config.json"), str)
MODELS = {}


class World:
    """A scene at rest, seen by the wrist camera as the arm's survey would see it."""

    def __init__(self, name: str = "tabletop", moved: dict | None = None):
        spec, self.pan_xy = scene.build(scene.load(name))
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("park").id)
        for body, (x, y, z) in (moved or {}).items():
            adr = self.model.joint(self.model.body(body).jntadr[0]).qposadr[0]
            self.data.qpos[adr:adr + 3] = (*(self.pan_xy + (x, y)), z)
        for _ in range(500):  # 1 s: objects settle
            mujoco.mj_step(self.model, self.data)
        self.own = scene.OwnBody()

    def survey(self) -> list[tabletop.View]:
        """Survey views: a picture at each pan and after a stereo turn each way."""
        views = []
        for pan in tabletop.SURVEY_PANS:
            first = self._picture(pan)
            turn = stereo.base_turn(first[1], self.pan_xy)
            views.append(tabletop.view(first, [self._picture(pan + turn),
                                               self._picture(pan - turn)]))
        return views

    def xy(self, body: str) -> np.ndarray:
        """True (x, y) of a body, for choosing where to click."""
        return self.data.xpos[self.model.body(body).id][:2].copy()

    def _picture(self, pan: float):
        pose = tabletop.SURVEY.copy()
        pose[0] = pan
        readings = dict(zip(scene.ARM_JOINTS, pose, strict=True))
        readings.update({name: paraflex.JAW_CLOSED for name in scene.JAW_JOINTS})
        for name, value in readings.items():
            self.data.joint(name).qpos[0] = value
        mujoco.mj_forward(self.model, self.data)
        rgb, _, camera = scene.capture(self.model, self.data, scene.CAMERA, scene.CAMERA_PIXELS)
        return rgb, camera, self.own.pixels(readings)


def make(world: World) -> tabletop.Tabletop:
    """Tabletop over `world`'s survey, sharing loaded models across tests."""
    if not MODELS:
        MODELS.update(reader=language.TaskReader(), detector=perception.Detector(),
                      verifier=perception.Verifier(), segmenter=perception.Segmenter())
    table = tabletop.Tabletop(world.pan_xy, **MODELS)
    table.survey(world.survey())
    return table


@unittest.skipUnless(HAVE_SCENE, "run `make fetch-resources` first")
class SurveyTests(unittest.TestCase):
    def test_height_map_shows_every_object_and_a_flat_table(self):
        world = World()
        table = tabletop.Tabletop(world.pan_xy)
        table.survey(world.survey())
        hmap, clear = table.hmap, np.ones(table.hmap.heights.shape, bool)
        for obj in scene.load("tabletop"):
            xy = world.xy(obj.name)
            self.assertGreater(hmap.highest(hmap.disc(xy, 0.015)), 0.003, obj.name)
            clear &= ~hmap.disc(xy, 0.06)
        self.assertLess(hmap.highest(clear), 0.0015)  # measured 0 mm


@unittest.skipUnless(HAVE_SCENE and HAVE_MODELS, "needs fetched scene and models")
class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World()
        cls.table = make(cls.world)

    def test_place_on_dish_targets_its_centre(self):
        goal = self.table.plan("put the toy lion on the orange saucer")
        self.assertLess(np.hypot(*(np.array(goal.place_xy) - self.world.xy("orange_saucer"))),
                        0.01)
        self.assertLess(np.hypot(goal.obj.x - self.world.xy("lion")[0],
                                 goal.obj.y - self.world.xy("lion")[1]), 0.01)

    def test_two_look_alikes_asks_which(self):
        with self.assertRaisesRegex(ValueError, "which brown saucer"):
            self.table.plan("put the toy lion on the brown saucer")

    def test_absent_object_refused_after_every_prompt(self):
        with self.assertRaisesRegex(ValueError, "can't find the teddy bear"):
            self.table.plan("put the teddy bear on the orange saucer")

    def test_no_destination_asks_where(self):
        with self.assertRaisesRegex(ValueError, "where should"):
            self.table.plan("pick up the toy lion")


@unittest.skipUnless(HAVE_SCENE and HAVE_MODELS, "needs fetched scene and models")
class ClickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World()
        cls.table = make(cls.world)

    def test_clicked_object_onto_clicked_dish(self):
        lion, names = self.table.select_at(self.world.xy("lion"))
        self.assertIn("lion", " ".join(names))  # measured: mountain lion, catamount, carnivore
        dish, _ = self.table.select_at(self.world.xy("orange_saucer") + (0.02, 0.0))
        self.assertEqual(dish.kind, "flat")
        goal = self.table.plan_clicked(lion, dish, None)
        self.assertLess(np.hypot(*(np.array(goal.place_xy) - self.world.xy("orange_saucer"))),
                        0.01)

    def test_bare_table_is_a_spot_not_an_object(self):
        spot = self.world.pan_xy + (0.20, 0.10)
        self.assertIsNone(self.table.select_at(spot))
        mario, _ = self.table.select_at(self.world.xy("mario"))
        goal = self.table.plan_clicked(mario, None, tuple(spot))
        self.assertEqual(goal.place_xy, tuple(spot))


if __name__ == "__main__":
    unittest.main()
