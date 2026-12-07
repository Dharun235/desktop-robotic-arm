import unittest

import numpy as np
from huggingface_hub import try_to_load_from_cache

from desktop_arm import perception

HAVE_MODELS = (perception.MODELS / perception.WEIGHTS).exists()
HAVE_CHECK = isinstance(try_to_load_from_cache(perception.CHECK_MODEL, "config.json"), str)


class CandidateTests(unittest.TestCase):
    def test_words_first_then_close_or_sure_labels_in_language_order(self):
        shortlist = [("lion", 1.0), ("tiger", 0.85), ("mr", 0.75), ("figurine", 0.7)]
        ranked = [("figurine", 0.9), ("lion", 0.8), ("mr", 0.3), ("tiger", 0.0)]
        self.assertEqual(perception.candidates("toy lion", shortlist, ranked),
                         ["toy lion", "figurine", "lion", "tiger"])

    def test_at_most_max_tries(self):
        names = [(f"n{i}", 0.9) for i in range(20)]
        self.assertEqual(len(perception.candidates("x", names, names)), perception.MAX_TRIES)


class FakeDetector:
    """Finds the object only when prompted with `works`, in view 1."""

    def __init__(self, works):
        self.works = works

    def detect(self, rgb, names, hidden=None, label=None, every=False):
        if names == [self.works] and rgb[0, 0, 0] == 1:
            return [perception.Detection2D(label, np.zeros((1, 2), int), 0.7, names[0])]
        return []


class FakeVerifier:
    def __init__(self, score):
        self.score = score

    def match(self, rgb, pixels, words):
        return self.score


class FindTests(unittest.TestCase):
    views = [np.zeros((2, 2, 3), np.uint8), np.ones((2, 2, 3), np.uint8)]

    def test_tries_prompts_until_found_and_reports_each(self):
        tries = []
        found = perception.find(FakeDetector("tiger"), FakeVerifier(0.5), "lion",
                                ["lion", "tiger", "leopard"], self.views,
                                on_try=lambda *t: tries.append((t[2], t[3] is None)))
        self.assertEqual(tries, [("lion", True), ("tiger", False)])
        self.assertEqual((found.detection.label, found.detection.prompt), ("lion", "tiger"))
        self.assertEqual((found.view, found.match), (1, 0.5))

    def test_hit_failing_check_is_rejected(self):
        found = perception.find(FakeDetector("tiger"), FakeVerifier(0.001), "lion",
                                ["lion", "tiger", "leopard"], self.views)
        self.assertIsNone(found.detection)
        self.assertEqual(found.tried, ("lion", "tiger", "leopard"))

    def test_not_found_lists_every_prompt(self):
        found = perception.find(FakeDetector("cat"), FakeVerifier(0.5), "lion",
                                ["lion", "tiger"], self.views)
        self.assertIsNone(found.detection)
        self.assertEqual(found.tried, ("lion", "tiger"))


@unittest.skipUnless(HAVE_MODELS, "run make fetch-resources for the YOLOE weights")
class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = perception.Detector()

    def test_shortlist_starts_with_exact_vocabulary_name(self):
        shortlist = self.detector.shortlist("lion")
        self.assertEqual(shortlist[0][0], "lion")
        self.assertIn("tiger", [name for name, _ in shortlist[:5]])
        self.assertEqual(len(shortlist), perception.SHORTLIST)

    def test_empty_table_finds_nothing(self):
        grey = np.full((480, 480, 3), 128, np.uint8)
        self.assertEqual(self.detector.detect(grey, ["toy lion"]), [])



@unittest.skipUnless(HAVE_CHECK, f"downloads {perception.CHECK_MODEL} on first use")
class VerifierTests(unittest.TestCase):
    def test_plain_grey_patch_is_not_a_lion(self):
        grey = np.full((200, 200, 3), 128, np.uint8)
        pixels = np.argwhere(np.ones((40, 40), bool)) + 80
        self.assertLess(perception.Verifier().match(grey, pixels, "toy lion"), perception.MIN_MATCH)


if __name__ == "__main__":
    unittest.main()
