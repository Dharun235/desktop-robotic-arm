import tempfile
import unittest
from pathlib import Path

import mujoco

from desktop_arm import paraflex, scene

HAVE_SCENE = paraflex.MODEL.exists() and scene.SCANNED_OBJECTS.exists()


class SceneFileTests(unittest.TestCase):
    def write(self, text):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "scene.toml"
        path.write_text(text)
        return path

    def test_optional_keys_are_read(self):
        self.assertEqual(scene.load("tabletop")[2].yaw, 0.5)

    def test_bad_scene_files_name_the_problem(self):
        entry = '[[object]]\nname = "a"\nasset = "X"\nscale = 1.0\nxy = [0.2, 0.0]\n'
        for text, message in [("", "no [[object]]"),
                              (entry + "colour = 'red'\n", "unknown keys ['colour']"),
                              ('[[object]]\nname = "a"\n', "missing ['asset', 'xy']"),
                              ('[[object]]\nname = "a"\nasset = "box"\nxy = [0.2, 0.0]\n',
                               "missing ['color', 'size']"),
                              (entry + entry, "names repeat")]:
            with self.assertRaisesRegex(ValueError, message.replace("[", r"\[")):
                scene.load(self.write(text))
        with self.assertRaisesRegex(FileNotFoundError, "scenes: .*tabletop"):
            scene.load("no_such_scene")


@unittest.skipUnless(HAVE_SCENE, "run `make fetch-resources` first")
class BuildTests(unittest.TestCase):
    def test_every_scene_writes_an_mjcf_that_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in sorted(scene.SCENES.glob("*.toml")):
                layout = scene.load(path)
                out = scene.write_mjcf(layout, Path(folder) / "scene.xml")
                model = mujoco.MjModel.from_xml_path(str(out))
                for obj in layout:
                    self.assertGreaterEqual(model.body(obj.name).id, 0, path.name)

    def test_jaw_follows_its_command_in_metres(self):
        spec, _ = scene.build(scene.load("tabletop"))
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("park").id)
        data.ctrl[model.actuator(scene.JAW_JOINTS[0]).id] = 0.01
        for _ in range(1000):  # 2 s
            mujoco.mj_step(model, data)
        self.assertAlmostEqual(float(data.joint(scene.JAW_JOINTS[0]).qpos[0]), 0.01, delta=0.001)

    def test_drawn_robot_matches_the_scene_at_a_survey_pose(self):
        spec, _ = scene.build(scene.load("tabletop"))
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("park").id)
        for name, value in zip(scene.ARM_JOINTS, (0.45, -0.782, 0.291, 1.544, 0.0),
                               strict=True):
            data.joint(name).qpos[0] = value
        mujoco.mj_forward(model, data)
        readings = {n: float(data.joint(n).qpos[0]) for n in (*scene.ARM_JOINTS,
                                                              *scene.JAW_JOINTS)}
        drawn = scene.OwnBody().pixels(readings)
        size = scene.CAMERA_PIXELS
        with mujoco.Renderer(model, size, size) as renderer:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=scene.CAMERA)
            geom = renderer.render()[..., 0]
        root = model.body_rootid[model.body("base").id]
        truth = (geom >= 0) & (model.body_rootid[model.geom_bodyid[geom]] == root)
        self.assertGreater(truth.sum(), 10000)
        self.assertLess((truth ^ drawn).mean(), 0.001)  # measured 0-11 px of 921 600


if __name__ == "__main__":
    unittest.main()
