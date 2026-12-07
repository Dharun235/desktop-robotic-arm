"""Choosing what to pick and where to put it, from wrist-camera survey views.

The arm (`arm_node`, through MoveIt) sweeps the wrist camera over SURVEY_PANS; at each pan it
takes a picture and two more after small base turns, and `view` turns them into a `View` with
stereo depth. `Tabletop` then grounds a typed command or clicks in those views
(docs/HOW_IT_WORKS.md):

1. language   the command -> object words, relation, target words
2. segment    text: YOLOE prompts give masks, SigLIP2 checks each against the words;
              click: MobileSAM masks what was clicked (`select`, `spot`)
3. locate     stereo depth inside the mask -> position, height, footprint (`localize`)
4. decide     grounding -> a `grounding.Goal`, checked against the height map

Nothing here moves the arm or reads the simulator: the only inputs are colour pictures, their
camera poses and the robot's own pixels. Commands that cannot be grounded raise ValueError
with a readable reason.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from desktop_arm import grasp, grounding, heightmap, language, localize, perception, runlog, stereo
from desktop_arm.frames import Camera
from desktop_arm.stereo import Picture

log = logging.getLogger(__name__)

ARM_KEEPOUT = 0.11  # m around the pan axis: the arm base is not an object
# Wrist camera looking down 0.33 m above the table, gripper closed so the fins stay compact.
SURVEY = np.array([0.0, -0.782, 0.291, 1.544, 0.0])
# Shoulder-pan angles of the survey sweep, rad. One view covers |y| < 0.21 m; an object put
# at y = 0.21 m was cut off by the image edge. +-0.45 rad extends cover to |y| < 0.27 m.
SURVEY_PANS = (0.0, 0.45, -0.45)


@dataclass(frozen=True, eq=False)
class View:
    """One wrist-camera look: RGB, stereo depth (m), camera pose and the robot's own pixels."""

    rgb: np.ndarray
    depth: np.ndarray
    camera: Camera
    robot: np.ndarray  # bool, the robot's own pixels: its orange fins were taken for an
    # "orange android", and at the hover pose they hid the object from the detector


def view(first: Picture, others: list[Picture]) -> View:
    """A `View` of `first`, with depth from stereo against `others` (the base-turned pictures)."""
    return View(first[0], stereo.depth_from_views(first, others), first[1], first[2])


def _contents_hidden(shown: View, pixels: np.ndarray) -> np.ndarray:
    """`shown.rgb` with whatever stands inside the box of `pixels` painted the dish's colour.

    The check crops the box around a mask; a toy lion on an orange saucer dropped the saucer's
    "orange saucer" score from 0.73 to 0.13, painted 0.68 (2026-12-06). The colour is the
    median of the mask's pixels lower than localize.FLAT_HEIGHT.
    """
    heights = localize.heights(shown.depth, shown.camera)
    rows, cols = pixels[:, 0], pixels[:, 1]
    low = heights[rows, cols] < localize.FLAT_HEIGHT
    if not low.any():
        return shown.rgb
    box = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    painted = shown.rgb.copy()
    painted[box][heights[box] >= localize.FLAT_HEIGHT] = np.median(
        shown.rgb[rows[low], cols[low]], axis=0).astype(shown.rgb.dtype)
    return painted


class Tabletop:
    """What the arm knows about the table from its last survey.

    `pan_xy` is the shoulder-pan axis (world x, y). Models load on first use (`load_models`,
    about 25 s) unless given. `on_find(words, i, n, prompt, detection, match)` reports each
    detector prompt tried (see `perception.find`).
    """

    def __init__(self, pan_xy: np.ndarray, reader: language.TaskReader | None = None,
                 detector: perception.Detector | None = None,
                 verifier: perception.Verifier | None = None,
                 segmenter: perception.Segmenter | None = None,
                 on_find: Callable[..., None] | None = None):
        self.pan_xy = np.asarray(pan_xy, float)
        self.reader, self.detector, self.verifier = reader, detector, verifier
        self.segmenter = segmenter
        self.on_find = on_find
        self.views: list[View] = []
        self.hmap: heightmap.HeightMap | None = None
        self.clicked: dict[localize.Object3D, tuple[int, np.ndarray]] = {}  # view, pixels
        self.marked: list[tuple[int, np.ndarray, str]] = []  # last decision: view, mask, label

    def load_models(self) -> None:
        """Load the language model, detector, checker and segmenter on first use."""
        self.reader = self.reader or language.TaskReader()
        self.detector = self.detector or perception.Detector()
        self.verifier = self.verifier or perception.Verifier()
        self.segmenter = self.segmenter or perception.Segmenter()

    def survey(self, views: list[View]) -> None:
        """Take a new survey: forget the last one's masks, build the height map."""
        self.views, self.clicked, self.marked = views, {}, []
        self.hmap = heightmap.build([(v.depth, v.camera, v.robot) for v in views],
                                    [self._keepout()])

    def find(self, words: str, text: str) -> localize.Object3D:
        """Find `words` in the survey views, then measure it.

        Raises ValueError naming every prompt tried when no detection passes the check, or
        asking which one when several things match.
        """
        self.load_models()
        names = self.detector.shortlist(words)
        prompts = perception.candidates(words, names,
                                        self.reader.rank(text, [n for n, _ in names]))
        report = None if self.on_find is None else \
            (lambda *step: self.on_find(words, *step))
        found = perception.find(self.detector, self.verifier, words, prompts,
                                [v.rgb for v in self.views], [v.robot for v in self.views],
                                report)
        log.info("find %r: tried %s; %s", words, ", ".join(found.tried),
                 f"accepted {found.detection.prompt!r} in view {found.view} "
                 f"(match {found.match:.3f})" if found.detection else "nothing passed the check")
        if found.detection is None:
            raise ValueError(f"I can't find the {words} (tried: {', '.join(found.tried)})")
        objects = localize.merge_views([[o for o, _ in self._sightings(
            words, found.detection.prompt)]])
        if not objects:
            raise ValueError(f"the {words} is at the edge of every view; I can't measure it")
        if len(objects) > 1:
            raise ValueError(f"which {words}? I see {len(objects)}: " + ", ".join(
                f"one at ({o.x - self.pan_xy[0]:.2f}, {o.y - self.pan_xy[1]:.2f})"
                for o in objects))
        return objects[0]

    def plan(self, text: str) -> grounding.Goal:
        """Ground a typed command in the survey. Raises ValueError if it cannot."""
        self.load_models()
        task = self.reader.read(text)
        log.info("command %r read as %s", text, task)
        obj = self.find(task.obj, text)
        target = self.find(task.target, text) if task.target else None
        self._check_apart(obj, target)
        return self._decide(obj, target, lambda: grounding.resolve(
            task, obj, target, self.hmap, grasp.MAX_OBJECT_WIDTH))

    def select(self, index: int, points: list[tuple[int, int, bool]]
               ) -> tuple[localize.Object3D, list[str]]:
        """The object clicked at `points` (row, col, keep) in survey view `index`, and names.

        MobileSAM masks it (keep=False points cut parts away), `localize` measures it, SigLIP2
        suggests names; the first becomes its label. ValueError when it cannot be measured.
        """
        self.load_models()
        shown = self.views[index]
        pixels = self.segmenter.mask(shown.rgb, points, shown.robot)
        obj = localize.localize(perception.Detection2D("object", pixels, 1.0, ""), shown.depth,
                                shown.camera, [self._keepout()]) if len(pixels) else None
        if obj is None:
            raise ValueError("I can't measure that: nothing standing on the table there, or it "
                             "is cut off by the image edge")
        names = self.verifier.names(self.verifier.embed(shown.rgb, pixels),
                                    self.detector.labels())
        obj = replace(obj, label=names[0])
        self.clicked[obj] = (index, pixels)
        log.info("clicked view %d at %s: %d pixels, names %s; %s", index, points, len(pixels),
                 names, runlog.describe(obj))
        return obj, names

    def select_at(self, point) -> tuple[localize.Object3D, list[str]] | None:
        """`select` the thing standing at world `point` (x, y[, z]), or None on bare table.

        Uses the survey view that sees the spot nearest its image centre; the pixel is the
        spot at the height map's height there (a click in a 3D view lands on the table plane).
        """
        x, y = float(point[0]), float(point[1])
        cell = self.hmap.disc((x, y), heightmap.CELL)
        z = self.hmap.highest(cell)
        if z <= localize.MIN_HEIGHT:
            return None
        seen = [(i, v.camera.project(np.array([x, y, z]))) for i, v in enumerate(self.views)]
        seen = [(i, p) for i, p in seen if p is not None and not self.views[i].robot[p]]
        if not seen:
            raise ValueError("no survey view sees that spot")
        def off_centre(sight: tuple[int, tuple[int, int]]) -> float:
            camera = self.views[sight[0]].camera
            return np.hypot(sight[1][0] - camera.height / 2, sight[1][1] - camera.width / 2)

        index, pixel = min(seen, key=off_centre)
        return self.select(index, [(*pixel, True)])

    def spot(self, index: int, row: int, col: int) -> tuple[float, float] | None:
        """World (x, y) of a clicked pixel showing bare table, or None if something is there."""
        shown = self.views[index]
        point = shown.camera.to_world(shown.camera.back_project(shown.depth)[row, col])
        return None if point[2] > localize.MIN_HEIGHT else (float(point[0]), float(point[1]))

    def plan_clicked(self, obj: localize.Object3D, target: localize.Object3D | None,
                     xy: tuple[float, float] | None) -> grounding.Goal:
        """Goal for clicked choices: `obj` on `target`, or at table `xy`."""
        self._check_apart(obj, target)
        return self._decide(obj, target, lambda: grounding.place_at(
            obj, target, xy, self.hmap, grasp.MAX_OBJECT_WIDTH))

    def _check_apart(self, obj: localize.Object3D, target: localize.Object3D | None) -> None:
        """ValueError when the object and the target are one thing seen twice."""
        if target is not None and np.hypot(target.x - obj.x, target.y - obj.y) < \
                localize.MERGE_DISTANCE:
            raise ValueError(f"the {obj.label} and the {target.label} look like the same object")

    def _decide(self, obj: localize.Object3D, target: localize.Object3D | None,
                ground: Callable[[], grounding.Goal]) -> grounding.Goal:
        """Mark the chosen objects' masks for display, then `ground` them into a goal."""
        self.marked = [(index, pixels, o.label) for o in (obj, target) if o is not None
                       for index in range(len(self.views)) for pixels in self._masks(o, index)]
        log.info("measured %s", "; ".join(runlog.describe(o) for o in (obj, target) if o))
        goal = ground()
        log.info("goal: %s, place at (%.3f, %.3f) on a %.0f mm support", goal.summary,
                 *goal.place_xy, goal.support_top * 1000)
        return goal

    def _keepout(self) -> tuple[float, float, float]:
        """The arm's own base as an (x, y, radius) disc to ignore."""
        return (float(self.pan_xy[0]), float(self.pan_xy[1]), ARM_KEEPOUT)

    def _sightings(self, words: str, prompt: str) -> list[tuple[localize.Object3D, float]]:
        """`prompt` detections in the survey views passing the check, measured, with scores.

        Every detection, not only the best per view, so a look-alike is not missed. Objects
        whose best check is under LOOK_ALIKE of the best object's, or of another kind (flat vs
        object), are dropped: an orange figure scored 0.48 as "orange saucer" against an
        occupied saucer's 0.68 (2026-12-06).
        """
        found = []
        for shown in self.views:
            for detection in self.detector.detect(shown.rgb, [prompt], shown.robot, label=words,
                                                  every=True):
                obj = localize.localize(detection, shown.depth, shown.camera, [self._keepout()])
                if obj is None:
                    continue
                rgb = _contents_hidden(shown, detection.pixels) if obj.kind == "flat" \
                    else shown.rgb
                match = self.verifier.match(rgb, detection.pixels, words)
                if match >= perception.MIN_MATCH:
                    found.append((obj, match))
        if not found:
            return []
        best_of = [max(m for p, m in found if np.hypot(p.x - o.x, p.y - o.y)
                       < localize.MERGE_DISTANCE) for o, _ in found]
        top = found[int(np.argmax(best_of))][0]
        return [(o, m) for (o, m), own in zip(found, best_of, strict=True)
                if own >= perception.LOOK_ALIKE * max(best_of) and o.kind == top.kind]

    def _masks(self, obj: localize.Object3D, index: int) -> list[np.ndarray]:
        """Pixel masks of `obj` in survey view `index`: its detector prompt, its click mask,
        or MobileSAM at where it stands."""
        shown = self.views[index]
        if obj.prompt:
            return [d.pixels for d in self.detector.detect(shown.rgb, [obj.prompt], shown.robot,
                                                            label=obj.label)]
        clicked = self.clicked.get(obj)
        if clicked is not None and clicked[0] == index:
            return [clicked[1]]
        if obj.kind == "flat":  # its centre may hold another object: prompt inside its rim
            ring = 0.3 * obj.size
            places = [(obj.x + dx, obj.y + dy, obj.top) for dx, dy in
                      ((ring, 0), (-ring, 0), (0, ring), (0, -ring))]
        else:
            places = [(obj.x, obj.y, (obj.base + obj.top) / 2)]
        pixels = [shown.camera.project(np.array(p)) for p in places]
        points = [(r, c, True) for r, c in (p for p in pixels if p is not None)
                  if not shown.robot[r, c]]
        return [self.segmenter.mask(shown.rgb, points, shown.robot)] if points else []

