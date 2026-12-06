import json
import shutil
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import mujoco
import numpy as np

from desktop_arm import web
from desktop_arm.frames import Camera
from desktop_arm.language import Task
from desktop_arm.tabletop import View


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.console = web.Console(SimpleNamespace(held=None))
        self.console.busy = False
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web.handler(self.console))
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def post(self, path, body):
        request = Request(self.url + path, json.dumps(body).encode(), method="POST")
        return urlopen(request).status

    def test_page_and_state(self):
        self.assertIn(b"Desktop arm", urlopen(self.url + "/").read())
        state = json.loads(urlopen(self.url + "/api/state").read())
        self.assertEqual((state["busy"], state["pick"], state["steps"]), (False, None, []))

    def test_job_queued_then_second_refused_while_busy(self):
        self.assertEqual(self.post("/api/click", {"view": 1, "row": 5, "col": 7}), 200)
        self.assertEqual(self.console.jobs.get_nowait(), ("click", 1, 5, 7, True))
        with self.assertRaises(HTTPError) as refused:
            self.post("/api/say", {"text": "pick up the lion"})
        self.assertEqual(refused.exception.code, 409)

    def test_bad_request_and_unknown_path(self):
        with self.assertRaises(HTTPError) as bad:
            self.post("/api/click", {"view": 0})
        self.assertEqual(bad.exception.code, 400)
        with self.assertRaises(HTTPError) as missing:
            self.post("/api/nothing", {})
        self.assertEqual(missing.exception.code, 404)


SCENE = """<mujoco><worldbody><light pos="0 0 1"/><geom type="plane" size="1 1 .1"/>
  <camera name="side" pos="0 -1 .5" xyaxes="1 0 0 0 .5 1"/>
  <camera name="wrist_cam" pos="0 0 1"/>
  <body pos="0 0 .3"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
</worldbody></mujoco>"""


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class RecordTests(unittest.TestCase):
    def test_record_while_busy_then_download(self):
        model = mujoco.MjModel.from_xml_string(SCENE)
        data = mujoco.MjData(model)
        console = web.Console(SimpleNamespace(held=None, model=model, data=data))
        server = ThreadingHTTPServer(("127.0.0.1", 0), web.handler(console))
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        captures, web.CAPTURES = web.CAPTURES, Path(folder.name)
        self.addCleanup(setattr, web, "CAPTURES", captures)

        def record(on):  # allowed while the arm is busy (console.busy starts True)
            urlopen(Request(url + "/api/record", json.dumps({"on": on}).encode(),
                            method="POST"))
            console._sync_recording()  # the main thread's part

        record(True)
        self.assertTrue(json.loads(urlopen(url + "/api/state").read())["recording"])
        for _ in range(250):  # 0.5 s falling
            mujoco.mj_step(model, data)
            console.recorder.hook(model, data)
        console._caption("> drop it", 0.5)
        self.assertGreaterEqual(console.recorder.frames, 25)  # 0.5 s moving + 0.5 s held, 25 fps
        record(False)
        state = json.loads(urlopen(url + "/api/state").read())
        self.assertEqual(len(state["videos"]), 1)
        video = urlopen(f"{url}/captures/{state['videos'][0]}").read()
        self.assertGreater(len(video), 1000)
        with self.assertRaises(HTTPError):  # only finished recordings are served
            urlopen(url + "/captures/other.mp4")


class StepTests(unittest.TestCase):
    def setUp(self):
        sim = SimpleNamespace(held=None, task=Task("place", "toy lion", "on", "orange saucer"),
                              found={}, seen=[], goal=None, waypoints=[], aligned_mm=[2.1],
                              grip_load=0.12, views=[], pan_xy=np.zeros(2))
        self.console = web.Console(sim)

    def status(self):
        return {s["key"]: s["status"] for s in self.console.state()["steps"]}

    def test_stages_advance_steps_and_fill_finished_ones(self):
        self.console._begin("put the toy lion on the orange saucer")
        self.console._stage("read")
        self.assertEqual(self.status()["understand"], "active")
        self.console._stage("detect")
        steps = {s["key"]: s for s in self.console.state()["steps"]}
        self.assertEqual(steps["understand"]["status"], "done")
        self.assertIn("move: toy lion", steps["understand"]["lines"])
        self.console._stage("lift")
        self.assertEqual([self.status()[k] for k in ("find", "plan", "move", "check")],
                         ["done", "done", "active", "waiting"])
        move = next(s for s in self.console.state()["steps"] if s["key"] == "move")
        self.assertIn("now: lift", move["lines"])
        self.assertIn("holding", " ".join(move["lines"]))

    def test_retry_resets_later_steps_and_refusal_fails_the_running_one(self):
        self.console._begin("put the toy lion on the orange saucer")
        for stage in ("read", "detect", "measure", "decide", "plan", "approach", "read"):
            self.console._stage(stage)
        self.assertEqual([self.status()[k] for k in ("understand", "find", "move")],
                         ["active", "waiting", "waiting"])
        self.console._fail("no room")
        self.assertEqual(self.status()["understand"], "failed")


class OverlayTests(unittest.TestCase):
    def test_marks_tint_mask_and_dim_robot(self):
        rgb = np.full((40, 40, 3), 200, np.uint8)
        robot = np.zeros((40, 40), bool)
        robot[30:] = True
        view = View(rgb, np.ones((40, 40)), Camera(50, 40, 40, np.zeros(3), np.eye(3)), robot)
        mask = np.argwhere(np.pad(np.ones((10, 10), bool), 15))
        image = web.overlay(view, [], [(mask, web.PICK_COLOUR)], [], [])
        self.assertEqual(image.shape, rgb.shape)
        self.assertGreater(image[20, 20, 1], image[20, 20, 0])  # tinted green inside
        self.assertTrue((image[35, 5] < 100).all())  # robot dimmed
        self.assertTrue((image[2, 2] == 200).all())  # elsewhere untouched


if __name__ == "__main__":
    unittest.main()
