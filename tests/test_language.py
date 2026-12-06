import importlib.util
import unittest

from desktop_arm import language
from desktop_arm.language import Task

HAVE_MODEL = importlib.util.find_spec("gliner2") is not None


class ResolveTests(unittest.TestCase):
    def test_pronoun_becomes_previous_object(self):
        self.assertEqual(language._resolve("It", "red block", "put it left"), "red block")

    def test_pronoun_without_previous_rejected(self):
        with self.assertRaisesRegex(ValueError, "Name the object first"):
            language._resolve("it", None, "put it left")

    def test_missing_object_rejected(self):
        with self.assertRaisesRegex(ValueError, "which object"):
            language._resolve(None, None, "put on the plate")


@unittest.skipUnless(HAVE_MODEL, "pip install gliner2")
class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = language.TaskReader()

    def test_place_on(self):
        self.assertEqual(self.reader.read("Put the red cube on the white plate."),
                         Task("place", "red cube", "on", "white plate"))

    def test_pick_any_object_name(self):
        self.assertEqual(self.reader.read("could you hand me the coffee mug"),
                         Task("pick", "coffee mug"))

    def test_into_means_on(self):
        self.assertEqual(self.reader.read("drop the screwdriver into the toolbox"),
                         Task("place", "screwdriver", "on", "toolbox"))

    def test_it_and_direction_without_target(self):
        self.assertEqual(self.reader.read("put it to the right", previous="yellow cylinder"),
                         Task("place", "yellow cylinder", "right", None))

    def test_in_front_of_is_not_in(self):
        task = self.reader.read("move the red block in front of the green cylinder")
        self.assertEqual(task.relation, "front")

    def test_rank_picks_label_for_described_object(self):
        ranked = self.reader.rank("grab the little plumber figure", ["plumber", "figurine", "pipe"])
        self.assertEqual(ranked[0][0], "figurine")  # measured 0.99 vs plumber 0.47


if __name__ == "__main__":
    unittest.main()
