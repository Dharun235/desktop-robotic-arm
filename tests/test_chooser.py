import threading
import unittest
from unittest import mock

import numpy as np

from desktop_arm import chooser
from desktop_arm.frames import Camera
from desktop_arm.grounding import Goal
from desktop_arm.heightmap import HeightMap
from desktop_arm.localize import Object3D

LION = Object3D("toy lion", "toy lion", "object", 0.3, -0.12, 0.04, 0.02, 0.05, 1.9, 900)


class CodecTests(unittest.TestCase):
    def test_round_trip_keeps_arrays_dataclasses_and_tuples(self):
        camera = Camera(60.0, 960, 960, np.array([0.1, 0.0, 0.3]), np.eye(3))
        hmap = HeightMap(np.array([[0.0, np.nan]]), (0.1, -0.2))
        value = {"camera": camera, "hmap": hmap, "robot": np.eye(3, dtype=bool),
                 "goal": Goal(LION, (0.23, 0.16), 0.006, "move the toy lion"), "n": np.int64(3)}
        back = chooser.decode(chooser.encode(value))
        np.testing.assert_array_equal(back["camera"].rotation, camera.rotation)
        np.testing.assert_array_equal(back["hmap"].heights, hmap.heights)
        self.assertEqual(back["hmap"].origin, (0.1, -0.2))
        self.assertEqual(back["robot"].dtype, bool)
        self.assertEqual(back["goal"], value["goal"])
        self.assertEqual(back["n"], 3)

    def test_unknown_types_are_refused_both_ways(self):
        with self.assertRaisesRegex(ValueError, "cannot send a object"):
            chooser.encode(object())
        with self.assertRaisesRegex(ValueError, "unknown type 'os'"):
            chooser.decode({"type": "os", "fields": {}})


class Fake:
    """Stands in for `Chooser`: answers commands, refuses one."""

    def survey(self, pan_xy, pictures):
        return {"pictures": len(pictures), "pan": pan_xy}

    def command(self, text):
        if "teddy" in text:
            raise ValueError("I can't find the teddy bear")
        return {"goal": Goal(LION, (0.23, 0.16), 0.006, text)}

    def click(self, xy):
        return {"xy": xy}


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = chooser.serve(Fake(), port=0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.client = chooser.Client(f"http://127.0.0.1:{cls.server.server_address[1]}")
        cls.client.wait()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_command_comes_back_as_a_goal(self):
        goal = self.client.command("put the toy lion on the orange saucer")["goal"]
        self.assertEqual(goal.obj, LION)
        self.assertEqual(goal.place_xy, (0.23, 0.16))

    def test_refusal_is_raised_in_the_caller(self):
        with self.assertRaisesRegex(ValueError, "teddy bear"):
            self.client.command("put the teddy bear on the saucer")

    def test_survey_sends_pictures(self):
        rgb = np.zeros((4, 4, 3), np.uint8)
        camera = Camera(60.0, 4, 4, np.zeros(3), np.eye(3))
        picture = (rgb, camera, np.zeros((4, 4), bool))
        reply = self.client.survey(np.array([0.04, 0.0]), [(picture, [picture, picture])])
        self.assertEqual(reply["pictures"], 1)


class StubTable:
    """`Tabletop` stand-in for the click state: the lion at x > 0.25, bare table elsewhere."""

    views, marked = [], []

    def __init__(self):
        self.clicked = {}

    def select_at(self, xy):
        if xy[0] < 0.25:
            return None
        self.clicked[LION] = (0, np.zeros((1, 2), int))
        return LION, ["toy lion", "lion"]

    def plan_clicked(self, obj, target, xy):
        return Goal(obj, xy, 0.0, f"move the {obj.label} to the clicked spot")


class ClickTests(unittest.TestCase):
    def setUp(self):
        self.chooser = chooser.Chooser(StubTable())
        patch = mock.patch.object(chooser, "image", lambda views, marked: np.zeros((1, 1, 3)))
        patch.start()
        self.addCleanup(patch.stop)

    def test_first_click_picks_second_places(self):
        first = self.chooser.click((0.3, -0.12))
        self.assertEqual(first["picked"], LION)
        self.assertIsNone(first["goal"])
        second = self.chooser.click((0.2, 0.1))
        self.assertEqual(second["goal"].place_xy, (0.2, 0.1))
        self.assertIsNone(self.chooser.picked)

    def test_bare_table_first_is_refused(self):
        with self.assertRaisesRegex(ValueError, "bare table"):
            self.chooser.click((0.1, 0.0))


if __name__ == "__main__":
    unittest.main()
