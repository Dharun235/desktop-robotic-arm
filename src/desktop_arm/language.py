"""Stage 1 (language): turn a typed instruction into a `Task` that names objects, no geometry.

    "put the red cube on the white plate"  ->  Task(place, red block, on, white plate)

`parse` is a deterministic rule-based parser covering pick/place verbs, colours, object
nouns and spatial relations; `parse_with_llm` asks a local Ollama model for the same `Task`
JSON when phrasing is free-form. A `Task` is only words: `grounding.resolve` checks it
against what the camera sees, so a language model can never send the arm somewhere
perception did not confirm. Both raise ValueError when the instruction is not understood.
"""

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from desktop_arm.perception import COLORS

KINDS = {
    "block": ("cube", "cubes", "block", "blocks", "box", "boxes", "square"),
    "cylinder": ("cylinder", "cylinders", "can", "cans", "round", "puck", "tube", "bottle"),
    "plate": ("plate", "plates", "tray", "mat", "pad", "zone", "target", "coaster", "dish"),
}
PICK_VERBS = ("pick up", "pick", "grab", "lift", "take", "hold")
PLACE_VERBS = ("put", "place", "move", "set", "drop", "stack", "bring", "carry")
RELATIONS = tuple(sorted((  # (phrase, relation); matched longest phrase first
    ("on top of", "on"), ("onto", "on"), ("into", "on"), ("inside", "on"), ("on", "on"),
    ("in", "on"), ("to the left of", "left"), ("left of", "left"), ("to the right of", "right"),
    ("right of", "right"), ("in front of", "front"), ("behind", "behind"),
    ("next to", "beside"), ("beside", "beside"), ("near", "beside"),
), key=lambda pair: -len(pair[0])))
SOLO_RELATIONS = {"left": "left", "right": "right", "forward": "behind", "away": "behind",
                  "closer": "front", "back": "front"}
RELATION_NAMES = ("on", "left", "right", "front", "behind", "beside")


@dataclass(frozen=True)
class Ref:
    """Reference to an object by colour and/or kind; None matches anything."""

    color: str | None = None
    kind: str | None = None

    def __str__(self) -> str:
        return " ".join(p for p in (self.color, self.kind) if p) or "object"


@dataclass(frozen=True)
class Task:
    """Parsed instruction. relation None = pick and hold; target None = relative to itself."""

    action: str  # "pick" or "place"
    obj: Ref
    relation: str | None = None
    target: Ref | None = None


def _ref(words: str) -> Ref:
    """Colour and kind named in a noun phrase; raises ValueError if neither is present."""
    tokens = words.split()
    color = next((t for t in tokens if t in COLORS), None)
    kind = next((k for t in tokens for k, nouns in KINDS.items() if t in nouns), None)
    if color is None and kind is None:
        raise ValueError(f"no colour or object word in {words!r}")
    return Ref(color, kind)


def parse(text: str, previous: Ref | None = None) -> Task:
    """Parse an instruction. `previous` resolves 'it'. Raises ValueError if not understood."""
    words = " ".join(re.sub(r"[^a-z ]", " ", text.lower()).split())
    words = re.sub(r"\b(the|a|an|please|now|then)\b", " ", words)
    words = " " + " ".join(words.split()) + " "
    verb = next((v for v in PICK_VERBS + PLACE_VERBS if f" {v} " in words), None)
    if verb is None:
        raise ValueError(f"no action verb in {text!r} (try 'put', 'move' or 'pick up')")
    rest = words.split(f" {verb} ", 1)[1].strip()
    if rest.endswith(" up"):  # "pick the red cube up"
        rest = rest[:-3]
    relation, target_words = None, ""
    for phrase, name in RELATIONS:
        match = re.search(rf"\b{phrase}\b", rest)
        if match:
            relation, target_words = name, rest[match.end():].strip()
            rest = rest[:match.start()].strip()
            break
    if relation is None:
        for word, name in SOLO_RELATIONS.items():
            if re.search(rf"\b(to )?{word}\b", rest):
                relation = name
                rest = re.sub(rf"\b(to )?(the )?{word}\b", " ", rest).strip()
                break
    obj = previous if rest in ("it", "that", "") and previous else _ref(rest)
    target = _ref(target_words) if target_words else None
    action = "pick" if verb in PICK_VERBS and relation is None else "place"
    if action == "place" and relation is None:
        raise ValueError(f"where should the {obj} go? e.g. 'on the white plate'")
    return Task(action, obj, relation, target)


def parse_with_llm(text: str, visible: list[str], model: str = "qwen2.5:1.5b",
                   host: str | None = None, timeout: float = 60.0) -> Task:
    """Ask a local Ollama model to fill the Task schema; validated before use.

    `visible` names the objects on the table (e.g. "red block") to give the model context.
    Needs `ollama serve` and `ollama pull <model>`; `host` defaults to $OLLAMA_URL or
    http://localhost:11434. Raises ValueError on a bad answer, URLError if Ollama is down.
    """
    host = host or os.environ.get("OLLAMA_URL", "http://localhost:11434")
    schema = {
        "type": "object",
        "properties": {
            "action": {"enum": ["pick", "place"]},
            "color": {"enum": [*COLORS, None]}, "kind": {"enum": [*KINDS, None]},
            "relation": {"enum": [*RELATION_NAMES, None]},
            "target_color": {"enum": [*COLORS, None]}, "target_kind": {"enum": [*KINDS, None]},
        },
        "required": ["action", "color", "kind", "relation", "target_color", "target_kind"],
    }
    scene = ", ".join(visible) or "nothing"
    prompt = (f"Objects on the table: {scene}. Kinds: block = cube/box, cylinder = can, "
              f"plate = tray/mat. Relations: on, left, right, front, behind, beside; "
              f"null relation means pick up and hold. Instruction: {text}")
    body = json.dumps({"model": model, "stream": False, "format": schema,
                       "options": {"temperature": 0},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    request = urllib.request.Request(f"{host}/api/chat", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.loads(json.loads(response.read())["message"]["content"])
    try:
        obj = Ref(answer["color"], answer["kind"])
        target = None
        if answer["target_color"] or answer["target_kind"]:
            target = Ref(answer["target_color"], answer["target_kind"])
        relation = answer["relation"]
        action = "pick" if relation is None else "place"
    except (KeyError, TypeError) as error:
        raise ValueError(f"LLM answer does not fit the schema: {answer}") from error
    if obj.color not in (*COLORS, None) or obj.kind not in (*KINDS, None):
        raise ValueError(f"LLM answer names an unknown object: {answer}")
    if relation not in (*RELATION_NAMES, None):
        raise ValueError(f"LLM answer has an unknown relation: {answer}")
    return Task(action, obj, relation, target)
