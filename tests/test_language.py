import json
import unittest
from unittest import mock

from desktop_arm import language
from desktop_arm.language import Ref, Task

VISIBLE = ["red block", "blue block", "white plate", "green cylinder"]


class ParseTests(unittest.TestCase):
    def test_place_on(self):
        self.assertEqual(language.parse("Put the red cube on the white plate."),
                         Task("place", Ref("red", "block"), "on", Ref("white", "plate")))

    def test_pick_up(self):
        self.assertEqual(language.parse("pick up the green can"),
                         Task("pick", Ref("green", "cylinder")))

    def test_in_front_of_is_not_in(self):
        task = language.parse("move the red block in front of the green cylinder")
        self.assertEqual(task.relation, "front")

    def test_it_uses_previous_object(self):
        task = language.parse("put it to the left", previous=Ref("red", "block"))
        self.assertEqual(task, Task("place", Ref("red", "block"), "left", None))

    def test_missing_destination_rejected(self):
        with self.assertRaisesRegex(ValueError, "where"):
            language.parse("move the red cube")

    def test_no_verb_rejected(self):
        with self.assertRaisesRegex(ValueError, "verb"):
            language.parse("red cube plate")


class LlmTests(unittest.TestCase):
    def test_answer_becomes_task(self):
        answer = {"action": "place", "color": "red", "kind": "block", "relation": "on",
                  "target_color": "white", "target_kind": "plate"}
        body = json.dumps({"message": {"content": json.dumps(answer)}}).encode()
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = body
        with mock.patch("urllib.request.urlopen", return_value=response):
            task = language.parse_with_llm("could you tidy the red thing onto the plate",
                                             VISIBLE)
        self.assertEqual(task, Task("place", Ref("red", "block"), "on", Ref("white", "plate")))

    def test_unknown_relation_rejected(self):
        answer = {"action": "place", "color": "red", "kind": "block", "relation": "under",
                  "target_color": None, "target_kind": None}
        body = json.dumps({"message": {"content": json.dumps(answer)}}).encode()
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = body
        with mock.patch("urllib.request.urlopen", return_value=response), \
                self.assertRaisesRegex(ValueError, "relation"):
            language.parse_with_llm("put the red block under the table", VISIBLE)


if __name__ == "__main__":
    unittest.main()
