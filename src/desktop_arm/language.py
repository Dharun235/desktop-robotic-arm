"""Stage 1 (language): fill a `Task` from a typed instruction with a small extraction model.

    "put the red cube on the white plate"  ->  Task(place, "red cube", on, "white plate")

`TaskReader` runs GLiNER2 (fastino/gliner2-large-v1, Apache-2.0, CPU) locally. Each field
of the task is described in one line (`FIELDS`); the model copies the matching words from
the sentence and picks the relation from a fixed list. No grammar rules: any phrasing and
any object name work. A `Task` is only words: `grounding.resolve` checks it against what
the camera sees, so the model can never send the arm somewhere perception did not confirm.

Measured on 65 hand-labelled instructions (25 written after the field text was fixed):
62/65 fully right, median 230 ms on an M2 CPU. gliner2-base-v1 was 3x faster but dropped
colour words ("grey usb stick" -> "usb stick"); Qwen3-0.6B with a JSON prompt was 50/65 at
630 ms.
"""

from dataclasses import dataclass

MODEL = "fastino/gliner2-large-v1"
FIELDS = {"command": [
    "object::str::the thing the user wants to pick up or move",
    "destination::str::the reference object where it should be placed",
    "relation::[on|in|into|left|right|front|behind|beside|near|none]::str::where relative "
    "to the destination; none = only pick up and hold",
]}
# Model choice -> relation. Extra choices give the model the words people use; None = hold.
RELATIONS = {"on": "on", "in": "on", "into": "on", "left": "left", "right": "right",
             "front": "front", "behind": "behind", "beside": "beside", "near": "beside",
             "none": None}
PRONOUNS = ("it", "that", "this", "them")


@dataclass(frozen=True)
class Task:
    """Instruction as words. relation None = pick and hold; target None = relative to itself."""

    action: str  # "pick" or "place"
    obj: str  # words naming the object, e.g. "red cube"
    relation: str | None = None  # on, left, right, front, behind, beside
    target: str | None = None  # words naming the reference object


class TaskReader:
    """Loads the extraction model once (about 16 s the first time, 2 GB RAM) and reads tasks."""

    def __init__(self, model: str = MODEL):
        from gliner2 import GLiNER2  # heavy import, only when a reader is made

        self.model = GLiNER2.from_pretrained(model)

    def read(self, text: str, previous: str | None = None) -> Task:
        """Task for `text`; `previous` names the last object and resolves 'it'.

        Raises ValueError when no object is found or 'it' has nothing to refer to.
        """
        found = (self.model.extract_json(text, FIELDS).get("command") or [{}])[0]
        relation = RELATIONS.get(found.get("relation") or "none")
        obj = _resolve(found.get("object"), previous, text)
        target = found.get("destination")
        target = _resolve(target, previous, text) if target else None
        return Task("pick" if relation is None else "place", obj, relation, target)


    def rank(self, text: str, labels: list[str]) -> list[tuple[str, float]]:
        """Order detector `labels` by how well each names the object to move in `text`.

        Returns (label, confidence) best first; used to pick YOLOE vocabulary prompts.
        """
        task = {"object": {"labels": labels, "multi_label": True, "cls_threshold": 0.0}}
        found = self.model.classify_text(text, task, threshold=0.0, include_confidence=True)
        scored = [(d["label"], float(d["confidence"])) for d in found.get("object") or []]
        return sorted(scored, key=lambda item: -item[1])


def _resolve(words: str | None, previous: str | None, text: str) -> str:
    """Object words with a pronoun replaced by `previous`; ValueError if there are none."""
    words = (words or "").strip().lower()
    if words in PRONOUNS:
        if previous is None:
            raise ValueError(f"what is '{words}' in {text!r}? Name the object first")
        return previous
    if not words:
        raise ValueError(f"which object? I found none in {text!r}")
    return words
