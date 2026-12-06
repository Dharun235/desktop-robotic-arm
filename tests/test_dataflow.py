import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:  # run as part of `discover -s tests`, or alone as tests.test_dataflow
    from test_tabletop import HAVE_MODELS, HAVE_SCENE, make_sim
except ImportError:
    from tests.test_tabletop import HAVE_MODELS, HAVE_SCENE, make_sim

from desktop_arm.frames import Camera
from desktop_arm.localize import Object3D

HAVE_DATAFLOW = all(importlib.util.find_spec(m) for m in ("dora", "rerun", "pyarrow"))
if HAVE_DATAFLOW:
    import pyarrow as pa
    import rerun as rr
    from dora.testing import MockNode

    from desktop_arm.dataflow import arm, messages, viewer

LION = Object3D("lion", "", "object", 0.30, -0.12, 0.041, 0.018, 0.052, 1.97, 900)


@unittest.skipUnless(HAVE_DATAFLOW, "pip install dora-rs dora-rs-cli rerun-sdk pyarrow")
class MessageTests(unittest.TestCase):
    def test_image_round_trip_keeps_pixels_and_camera(self):
        rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        camera = Camera(45.0, 4, 6, np.array([0.1, 0.2, 0.3]), np.eye(3)[[1, 0, 2]])
        back, seen = messages.read_image(*messages.image(rgb, camera))
        np.testing.assert_array_equal(back, rgb)
        self.assertEqual((seen.fovy_deg, seen.height, seen.width), (45.0, 4, 6))
        np.testing.assert_allclose(seen.rotation, camera.rotation)

    def test_objects_round_trip_with_extra_columns(self):
        value = messages.objects([LION], view=[2], names=[["lion", "cat"]])
        self.assertEqual(messages.read_objects(value), [LION])
        self.assertEqual(value.to_pylist()[0]["names"], ["lion", "cat"])
        self.assertEqual(messages.read_objects(messages.objects([])), [])


@unittest.skipUnless(HAVE_DATAFLOW and HAVE_SCENE, "needs dora, rerun and the fetched scene")
class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        rr.init("test", strict=True)  # a dropped log (bad argument) raises instead of warning
        rr.save(Path(self.folder.name) / "test.rrd")

    def tearDown(self):
        rr.disconnect()
        self.folder.cleanup()

    def test_every_message_kind_logs(self):
        view = viewer.Viewer()
        rr.send_blueprint(viewer.blueprint(view.pan_xy))
        camera = Camera(45.0, 24, 32, np.array([0.2, 0.0, 0.3]), np.eye(3))
        image, metadata = messages.image(np.zeros((24, 32, 3), np.uint8), camera)
        for output, value, meta in [
                ("qpos", pa.array(view.data.qpos.copy()), {}),
                ("joints", pa.array(np.zeros(6, np.float32)), {"grip_load": 0.1}),
                ("wrist_image", image, metadata),
                ("survey_image", image, {**metadata, "view": 0}),
                ("segments", messages.objects([LION], view=[0], names=[["lion"]],
                                              box=[[1, 2, 10, 12]]), {}),
                ("table", messages.objects([LION]), {}),
                ("measured", messages.objects([]), {}),
                ("goal", messages.record(summary="s", label="lion", x=0.3, y=0.0,
                                         support_top=0.005), {}),
                ("goal", messages.record(summary="s", label="lion", x=float("nan"), y=0.0,
                                         support_top=0.0), {}),
                ("stage", messages.text("read"), {}),
                ("result", messages.record(command="c", ok=False, summary="refused: x",
                                           error_mm=0.0, attempts=0, notes=["n"]), {})]:
            view.handle(output, value, {**meta, "sim_time": 1.0})
        self.assertIn(view.model.body("lion").id, view.bodies)  # scanned toys are drawn
        self.assertGreater(len(view.bodies), 10)


@unittest.skipUnless(HAVE_DATAFLOW and HAVE_SCENE and HAVE_MODELS,
                     "needs dora, rerun, the fetched scene and models")
class ArmNodeTests(unittest.TestCase):
    def test_command_streams_state_stages_and_a_measured_result(self):
        node = MockNode([("command", pa.array(["pick up the little plumber figure"])),
                         ("tick", pa.array([0]))])
        sent = []
        send = node.send_output
        node.send_output = lambda o, v, m=None: (sent.append((o, v, m)), send(o, v, m))[1]
        arm.Arm(node, make_sim(), realtime=False).run()
        kinds = {o for o, _, _ in sent}
        self.assertTrue({"joints", "qpos", "wrist_image", "survey_image", "segments", "table",
                         "measured", "goal", "stage", "result"} <= kinds, kinds)
        stages = [v[0].as_py() for o, v, _ in sent if o == "stage"]
        self.assertEqual(stages[:2], ["read", "detect"])
        self.assertIn("grasp", stages)
        result = next(v for o, v, _ in sent if o == "result").to_pylist()[0]
        self.assertTrue(result["ok"], result)
        self.assertTrue(all("sim_time" in m for _, _, m in sent))
        with tempfile.TemporaryDirectory() as folder:  # the viewer takes all of it
            rr.init("arm", strict=True)
            rr.save(Path(folder) / "arm.rrd")
            view = viewer.Viewer()
            for output, value, metadata in sent:
                view.handle(output, value, metadata)
            rr.disconnect()


if __name__ == "__main__":
    unittest.main()
