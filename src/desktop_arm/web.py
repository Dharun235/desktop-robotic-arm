"""Web page for the tabletop arm: what it sees, what it decides, step by step.

    python -m desktop_arm.web              # then open http://localhost:8000

One page (`web.html`): type a command, or click the object in a survey image and then where
it goes (right-click trims the mask) and press Go. The survey images show everything standing
on the table (outlined, named) and the chosen objects; the live side and wrist cameras follow
the arm; a step list shows each pipeline stage as it runs: Understand, Find (with the accepted
cut-outs), Measure, Decide, Plan, Move (wrist-camera correction, grip load) and Check.
Record / Stop writes the side and wrist cameras, with each command and its result as captions,
to `captures/web-<time>.mp4` (needs ffmpeg) and links it on the page.

`Console` holds the page's state. The robot, MuJoCo rendering and the models run in the main
thread (OpenGL contexts and MPS stay on one thread); the HTTP server threads only queue jobs
and read snapshots. A job sent while another runs is refused (HTTP 409).
"""

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread

import cv2
import mujoco
import numpy as np

from desktop_arm import localize, monitor, perception, runlog, tabletop
from desktop_arm.recording import Recorder
from desktop_arm.sim import REPO_ROOT

log = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("web.html")
CAPTURES = REPO_ROOT / "captures"  # recorded videos; git-ignored
RECORD_PIXELS = 400  # each camera in a recording, square (as `tabletop --record`)
LIVE_PIXELS = 320  # each live camera, square
LIVE_EVERY = 25  # physics steps between live frames: 20 per simulated second at 2 ms steps
VIEW_SCALE = 0.5  # survey images are sent at half their 960 px size
CROP_PIXELS = 150  # height of the cut-outs shown in the step list
PICK_COLOUR, PLACE_COLOUR = (60, 200, 90), (70, 140, 255)  # RGB, as on the page
STEPS = ("understand", "find", "measure", "decide", "plan", "move", "check")  # shown in order
STEP_OF_STAGE = {"read": "understand", "detect": "find", "measure": "measure",
                 "decide": "decide", "plan": "plan", "check": "check"}  # others: "move"


@dataclass(frozen=True)
class Choice:
    """A clicked choice: the object masked at `points` in survey view `view`, or a table spot."""

    view: int
    points: tuple[tuple[int, int, bool], ...]  # (row, col, keep), survey-image pixels
    obj: localize.Object3D | None = None
    names: tuple[str, ...] = ()
    xy: tuple[float, float] | None = None  # bare-table spot, world m


class Console:
    """State behind the page and the jobs it asks for; `run` serves them on this thread."""

    def __init__(self, sim: tabletop.TabletopSim):
        self.sim = sim
        self.jobs: Queue = Queue()
        self.lock = Lock()
        self.busy = True  # until the models are loaded and the first survey is done
        self.stage = "starting"
        self.version = 0  # bumped when the survey images change
        self.live = b""
        self.views: list[bytes] = []
        self.images: dict[str, bytes] = {}  # cut-outs shown in the step list
        self.steps: list[dict] = []  # see `_begin`
        self.task = ""  # the command the steps describe
        self.notice = ""  # why the last job was refused, shown until the next job
        self.pick: Choice | None = None
        self.place: Choice | None = None
        self.recording = False  # asked for by the page; `_sync_recording` acts on it
        self.recorder: Recorder | None = None
        self.videos: list[str] = []  # finished recordings in CAPTURES, oldest first
        self.handlers = {"look": self._look, "say": self._say, "click": self._click,
                         "clear": self._clear, "go": self._go}

    def submit(self, job: tuple) -> str | None:
        """Queue `job` (name, args...); returns the reason it was refused, or None."""
        with self.lock:
            if self.busy:
                return f"busy: {self.stage}"
            self.busy = True
        self.jobs.put(job)
        return None

    def record(self, on: bool) -> None:
        """Ask to start or stop recording; the main thread does it (rendering lives there)."""
        with self.lock:
            self.recording = on

    def state(self) -> dict:
        """What the page shows, as JSON-ready values."""
        with self.lock:
            return {"busy": self.busy, "stage": self.stage,
                    "version": self.version, "views": len(self.views),
                    "pixels": tabletop.SURVEY_PIXELS,
                    "pick": _describe(self.pick), "place": _describe(self.place),
                    "holding": self.sim.held[0].label if self.sim.held else None,
                    "task": self.task, "steps": [dict(s) for s in self.steps],
                    "notice": self.notice, "recording": self.recording,
                    "videos": self.videos[-3:]}

    def run(self) -> None:
        """Load models, survey, then serve jobs forever (call from the main thread)."""
        renderer = mujoco.Renderer(self.sim.model, LIVE_PIXELS, LIVE_PIXELS)
        steps = 0

        def live(model: mujoco.MjModel, data: mujoco.MjData) -> None:
            nonlocal steps
            steps += 1
            if self.recorder is not None:
                self.recorder.hook(model, data)
            if steps % LIVE_EVERY == 0:
                self._render_live(renderer)
                self._sync_recording()

        self.sim.arm.on_step = live
        self.sim.on_stage = self._stage
        self.sim.on_find = self._found
        self._render_live(renderer)
        self._do(("look",))
        while True:
            self._sync_recording()
            try:
                job = self.jobs.get(timeout=0.2)
            except Empty:
                continue
            self._do(job)

    def _do(self, job: tuple) -> None:
        """Run one job; a refusal fails the running step and is shown. Then go idle."""
        self.notice = ""
        log.info("job %s", job)
        try:
            self.handlers[job[0]](*job[1:])
        except ValueError as error:
            log.warning("refused: %s", error)
            self.notice = str(error)
            self._fail(str(error))
            self._caption(f"> {self.task}\nrefused: {error}", 3.0)
        finally:
            with self.lock:
                self.busy, self.stage = False, "ready"

    def _sync_recording(self) -> None:
        """Start or finish the recording the page asked for."""
        with self.lock:
            wanted = self.recording
        if wanted and self.recorder is None:
            path = CAPTURES / f"web-{datetime.now():%Y%m%d-%H%M%S}.mp4"
            self.recorder = Recorder(self.sim.model, path, ("side", "wrist_cam"), RECORD_PIXELS)
            self.recorder.caption("ready")
            self.recorder.hook(self.sim.model, self.sim.data)
            log.info("recording to %s", path)
        elif not wanted and self.recorder is not None:
            path = self.recorder.close()
            self.recorder = None
            log.info("recorded %s", path)
            with self.lock:
                self.videos.append(path.name)

    def _caption(self, text: str, seconds: float) -> None:
        """Caption the recording (if one runs) and hold the frame so it can be read."""
        if self.recorder is not None:
            self.recorder.caption(text)
            self.recorder.hold(seconds)

    # --- jobs ---------------------------------------------------------------------------

    def _look(self) -> None:
        """Survey the table and outline everything standing on it."""
        self._stage("look")
        if self.sim.held is None:
            self.sim.survey()
        self._outline()

    def _say(self, text: str) -> None:
        """Run a typed command."""
        self.pick = self.place = None
        self._begin(text)
        self._report(self.sim.command(text))

    def _click(self, view: int, row: int, col: int, keep: bool) -> None:
        """A click on survey image `view`: the first chooses the pick, the next where it goes.

        A left click on the same image as the last mask adds to it; a right click cuts a part
        away from the last mask. Where it goes may be bare table (a spot, no mask).
        """
        role = "pick" if self.pick is None or (not keep and self.place is None) else "place"
        current = self.pick if role == "pick" else self.place
        refine = current is not None and current.obj is not None and current.view == view
        if role == "place" and keep and not refine:
            xy = self.sim.spot(view, row, col)
            if xy is not None:
                self.place = Choice(view, ((row, col, True),), xy=xy)
                self._draw_views()
                return
        points = (current.points if refine else ()) + ((row, col, keep),)
        if not any(keep for *_, keep in points):
            raise ValueError("left-click the object first; right-click cuts parts away")
        obj, names = self.sim.select(view, list(points))
        choice = Choice(view, points, obj, tuple(names))
        if role == "pick":
            self.pick = choice
        else:
            self.place = choice
        self._draw_views()

    def _clear(self) -> None:
        """Forget both clicked choices."""
        self.pick = self.place = None
        self._draw_views()

    def _go(self) -> None:
        """Run the clicked choices: pick, then place (or hold when no place was clicked).

        A refusal keeps both choices, so only the wrong one needs a new click.
        """
        if self.pick is None and self.sim.held is None:
            raise ValueError("click the object to pick first")
        pick, place = self.pick, self.place
        what = _describe(pick) if pick else f"the {self.sim.held[0].label}"
        self._begin(f"{what} → {_describe(place) or 'hold it'}", pick, place)
        result = self.sim.command_clicked(pick and pick.obj, place and place.obj,
                                          place and place.xy)
        self.pick = self.place = None
        self._report(result)

    # --- the step list ------------------------------------------------------------------

    def _begin(self, task: str, pick: Choice | None = None, place: Choice | None = None
               ) -> None:
        """Reset the step list for a new command; clicked choices fill Understand and Find."""
        self._caption(f"> {task}", 1.5)
        with self.lock:
            self.task = task
            self.images = {}
            self.steps = [{"key": key, "title": key.capitalize(), "status": "waiting",
                           "lines": [], "images": []} for key in STEPS]
        if pick is None and place is None:
            return
        self._set("understand", "done", ["clicked"])
        lines, images = [], []
        for choice, role, colour in ((pick, "pick", PICK_COLOUR), (place, "put", PLACE_COLOUR)):
            if choice is None or choice.obj is None:
                continue
            lines.append(f"{role}: looks like {', '.join(choice.names)}")
            images.append(self._crop(role, self.sim.views[choice.view].rgb,
                                     self.sim.clicked[choice.obj][1], colour, choice.names[0]))
        if place is not None and place.xy is not None:
            lines.append(f"put: bare table at {_at(self.sim, *place.xy)}")
        if pick is None:
            lines.insert(0, f"pick: the {self.sim.held[0].label} already in the gripper")
        self._set("find", "done", lines, images)

    def _stage(self, stage: str) -> None:
        """Pipeline stage hook: move the step list along and fill in finished steps."""
        with self.lock:
            self.stage = stage
            active = next((s["key"] for s in self.steps if s["status"] == "active"), None)
        key = STEP_OF_STAGE.get(stage, "move")
        if stage == "look" or not self.steps:
            return
        order = list(STEPS)
        if active is not None and order.index(key) < order.index(active):  # a retry
            for later in order[order.index(key):]:
                self._set(later, "waiting", [])
            self._add(key, "Trying again after a problem.")
        for earlier in order[:order.index(key)]:
            if self._status(earlier) in ("active", "waiting"):
                self._finish(earlier)
        if key == "move":
            self._set("move", "active", self._move_lines(stage))
        elif self._status(key) != "active":
            self._set(key, "active")
        if stage == "measure" and self.pick is None:
            self._draw_views()  # the survey's named objects, before deciding
        if key == "plan" and self.pick is None:
            self._draw_views(found=True)

    def _finish(self, key: str) -> None:
        """Mark step `key` done with what the robot decided there (read from the sim)."""
        sim, lines, images = self.sim, [], []
        if key == "understand" and sim.task is not None:
            task = sim.task
            lines = [f"move: {task.obj}"]
            lines.append(f"where: {task.relation} the {task.target}" if task.target else
                         "where: just pick it up and hold it" if task.relation is None else
                         f"where: {task.relation} of where it is now")
        elif key == "find":
            for words, found in sim.found.items():
                if found.detection is not None:
                    colour = PICK_COLOUR if sim.task and words == sim.task.obj else PLACE_COLOUR
                    images.append(self._crop(words, sim.views[found.view].rgb,
                                             found.detection.pixels, colour,
                                             f"{words} · check {found.match:.2f}"))
            lines = None  # keep the per-prompt lines written while finding
        elif key == "measure":
            named = [o for o in sim.seen if o.label != localize.OBSTACLE]
            lines = [f"{o.label}: {_size(o)}, at {_at(sim, o.x, o.y)}" for o in named]
            others = len(sim.seen) - len(named)
            lines.append(f"{others} other thing{'s' * (others != 1)} to steer around")
        elif key == "decide" and sim.goal is not None:
            goal = sim.goal
            lines = [goal.summary]
            if goal.place_xy is not None:
                lines.append(f"goal {_at(sim, *goal.place_xy)}, surface "
                             f"{goal.support_top * 1000:.0f} mm up, counts within "
                             f"{goal.tolerance * 1000:.0f} mm")
                lines.append("clear of other objects, in camera view")
        elif key == "plan" and sim.waypoints:
            stages = list(dict.fromkeys(w.stage for w in sim.waypoints))
            lines = [f"{len(sim.waypoints)} arm poses: {' → '.join(stages)}"]
        elif key == "move":
            lines = self._move_lines(None)
        self._set(key, "done", lines, images or None)

    def _move_lines(self, now: str | None) -> list[str]:
        """What the Move step shows: sensor readings so far and the current motion."""
        sim = self.sim
        lines = [f"{'wrist camera' if i == 0 else 'looked again'}: object {mm:.1f} mm from "
                 f"{'where the survey saw it' if i == 0 else 'the new aim'}"
                 + (" → re-aimed" if mm * 1e-3 >= monitor.ALIGN_TOLERANCE else "")
                 for i, mm in enumerate(sim.aligned_mm)]
        if sim.grip_load is not None:
            lines.append(f"grip load after lifting: {abs(sim.grip_load):.2f} "
                         f"({'holding' if monitor.holding(sim.grip_load) else 'empty'})")
        if now is not None:
            lines.append(f"now: {now}")
        return lines

    def _report(self, result: tabletop.CommandResult) -> None:
        """Close the step list with the outcome, log it and refresh the survey images."""
        if self._status("move") == "active":
            self._finish("move")
        verdict = "problem" if not result.sensed else \
            "holding it" if self.sim.held is not None else "seen at the goal"
        lines = [f"{verdict}: {result.summary}"]
        lines += list(result.notes)
        if result.attempts > 1:
            lines.append(f"took {result.attempts} attempts")
        if result.error_mm:
            lines.append(f"sim ground truth: {result.error_mm} mm from the goal")
        self._set("check", "done" if result.sensed else "failed", lines)
        self._caption(f"> {self.task}\n{'PASS' if result.success else 'FAIL'}: {result.summary}"
                      f", error {result.error_mm} mm", 2.0)
        self._outline()

    def _fail(self, reason: str) -> None:
        """Mark the running step failed with `reason`."""
        with self.lock:
            active = next((s for s in self.steps if s["status"] == "active"), None)
            if active is not None:
                active["status"] = "failed"
                active["lines"] = active["lines"] + [reason]

    def _status(self, key: str) -> str:
        """Status of step `key`."""
        with self.lock:
            return next(s["status"] for s in self.steps if s["key"] == key)

    def _set(self, key: str, status: str, lines: list[str] | None = None,
             images: list[dict] | None = None) -> None:
        """Set step `key`'s status; replace its lines and images when given."""
        with self.lock:
            step = next(s for s in self.steps if s["key"] == key)
            step["status"] = status
            if lines is not None:
                step["lines"] = lines
            if images is not None:
                step["images"] = images

    def _add(self, key: str, line: str) -> None:
        """Append a line to step `key`."""
        with self.lock:
            step = next(s for s in self.steps if s["key"] == key)
            step["lines"] = step["lines"] + [line]

    def _found(self, words: str, i: int, n: int, prompt: str,
               detection: perception.Detection2D | None, match: float) -> None:
        """Find-progress hook: one line per detector prompt tried."""
        if detection is None:
            seen = "not seen"
        elif match >= perception.MIN_MATCH:
            seen = f"seen, check {match:.2f} ✓"
        else:
            seen = f"seen, check {match:.3f}: not it"
        if self.steps:
            self._add("find", f"{words}: try {i}/{n} '{prompt}': {seen}")

    def _crop(self, name: str, rgb: np.ndarray, pixels: np.ndarray,
              colour: tuple[int, int, int], caption: str) -> dict:
        """Store a cut-out of `pixels` (outlined) for the step list; returns its image entry."""
        image = rgb.copy()
        _outline(image, pixels, colour, 3)
        rows, cols = pixels[:, 0], pixels[:, 1]
        pad = int(0.3 * max(np.ptp(rows), np.ptp(cols))) + 12
        crop = image[max(rows.min() - pad, 0):rows.max() + pad + 1,
                     max(cols.min() - pad, 0):cols.max() + pad + 1]
        crop = cv2.resize(crop, None, fx=CROP_PIXELS / crop.shape[0],
                          fy=CROP_PIXELS / crop.shape[0], interpolation=cv2.INTER_AREA)
        key = f"{len(self.images)}-{''.join(c for c in name if c.isalnum())}"
        with self.lock:
            self.images[key] = _jpeg(crop)
        return {"src": f"/img/{key}.jpg", "caption": caption}

    # --- pictures -----------------------------------------------------------------------

    def _outline(self) -> None:
        """Split the survey images into named objects (`TabletopSim.segment`) and draw them."""
        self.sim.segment()
        self._draw_views()

    def _render_live(self, renderer: mujoco.Renderer) -> None:
        """Encode the side and wrist cameras side by side as the live JPEG."""
        frames = []
        for camera in ("side", "wrist_cam"):
            renderer.update_scene(self.sim.data, camera=camera)
            frames.append(renderer.render())
        live = _jpeg(np.hstack(frames))
        with self.lock:
            self.live = live

    def _draw_views(self, found: bool = False) -> None:
        """Redraw the survey images: outlines, clicked choices, and with `found` the objects
        the running typed command found (the one to move green, its target blue)."""
        views = []
        for index, view in enumerate(self.sim.views):
            marked, points, spots = [], [], []
            for choice, colour in ((self.pick, PICK_COLOUR), (self.place, PLACE_COLOUR)):
                if choice is None or choice.view != index:
                    continue
                if choice.xy is not None:
                    spots.append((*choice.points[0][:2], colour))
                    continue
                marked.append((self.sim.clicked[choice.obj][1], colour))
                points += [(row, col, keep, colour) for row, col, keep in choice.points]
            if found:
                labels = list(dict.fromkeys(label for _, _, label in self.sim.marked))
                marked += [(pixels, PICK_COLOUR if label == labels[0] else PLACE_COLOUR)
                           for shown, pixels, label in self.sim.marked if shown == index]
            named = [(seg.pixels, seg.obj.label) for seg in self.sim.segments
                     if seg.view == index]
            image = overlay(view, named, marked, points, spots)
            views.append(_jpeg(cv2.resize(image, None, fx=VIEW_SCALE, fy=VIEW_SCALE,
                                          interpolation=cv2.INTER_AREA)))
        with self.lock:
            self.views = views
            self.version += 1


def overlay(view: tabletop.View, outlined: list[tuple[np.ndarray, str]],
            marked: list[tuple[np.ndarray, tuple[int, int, int]]],
            points: list[tuple[int, int, bool, tuple[int, int, int]]],
            spots: list[tuple[int, int, tuple[int, int, int]]]) -> np.ndarray:
    """A survey image with what the arm sees drawn on it; the robot's own pixels dimmed.

    `outlined`: (pixels, name) of everything on the table, thin white outlines. `marked`:
    (pixels, colour) masks tinted and outlined. `points`: clicks (row, col, keep, colour),
    removals in red. `spots`: (row, col, colour) clicked table spots, a cross.
    """
    image = view.rgb.copy()
    image[view.robot] //= 3
    for pixels, name in outlined:
        _outline(image, pixels, (255, 255, 255), 2)
        top = pixels[np.argmin(pixels[:, 0])]
        org = (max(int(top[1]) - 40, 4), max(int(top[0]) - 12, 28))
        for colour, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(image, name, org, cv2.FONT_HERSHEY_SIMPLEX, 0.95, colour, width,
                        cv2.LINE_AA)
    for pixels, colour in marked:
        tint = image[pixels[:, 0], pixels[:, 1]].astype(float)
        image[pixels[:, 0], pixels[:, 1]] = (0.55 * tint + 0.45 * np.array(colour)).astype(
            np.uint8)
        _outline(image, pixels, colour, 4)
    for row, col, keep, colour in points:
        cv2.circle(image, (col, row), 10, colour if keep else (230, 60, 60), -1, cv2.LINE_AA)
        cv2.circle(image, (col, row), 10, (255, 255, 255), 2, cv2.LINE_AA)
    for row, col, colour in spots:
        cv2.drawMarker(image, (col, row), colour, cv2.MARKER_CROSS, 44, 5, cv2.LINE_AA)
    return image


def _outline(image: np.ndarray, pixels: np.ndarray, colour: tuple, width: int) -> None:
    """Draw the outer contour of the region `pixels` onto `image` in place."""
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[pixels[:, 0], pixels[:, 1]] = 1
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, colour, width, cv2.LINE_AA)


def _size(obj: localize.Object3D) -> str:
    """Footprint and height in words."""
    if obj.kind == "flat":
        return f"flat, {obj.size * 1000:.0f} mm across"
    return (f"{obj.width * 1000:.0f} x {obj.length * 1000:.0f} mm, "
            f"{obj.height * 1000:.0f} mm tall")


def _at(sim: tabletop.TabletopSim, x: float, y: float) -> str:
    """World position relative to the arm's pan axis, as the page shows it."""
    return f"({x - sim.pan_xy[0]:.2f}, {y - sim.pan_xy[1]:.2f}) m"


def _describe(choice: Choice | None) -> str | None:
    """A choice as the page shows it."""
    if choice is None:
        return None
    if choice.obj is None:
        return "a spot on the table"
    return f"{choice.names[0]} ({_size(choice.obj)})"


def _jpeg(rgb: np.ndarray) -> bytes:
    """JPEG bytes of an RGB image."""
    return cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def handler(console: Console) -> type[BaseHTTPRequestHandler]:
    """HTTP handler class serving the page, images and JSON API of `console`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._send(json.dumps(console.state()).encode(), "application/json")
            if path == "/live.jpg":
                return self._send(console.live, "image/jpeg")
            if path.startswith("/captures/") and path[10:] in console.videos:
                return self._send((CAPTURES / path[10:]).read_bytes(), "video/mp4")
            image = None
            with console.lock:
                if path.startswith("/view/") and path.endswith(".jpg"):
                    index = path[6:-4]
                    if index.isdigit() and int(index) < len(console.views):
                        image = console.views[int(index)]
                elif path.startswith("/img/") and path.endswith(".jpg"):
                    image = console.images.get(path[5:-4])
            if image is None:
                return self.send_error(404)
            self._send(image, "image/jpeg")

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0))
                              or b"{}")
            jobs = {"/api/say": lambda: ("say", str(body["text"]).strip()),
                    "/api/click": lambda: ("click", int(body["view"]), int(body["row"]),
                                           int(body["col"]), bool(body.get("keep", True))),
                    "/api/clear": lambda: ("clear",),
                    "/api/go": lambda: ("go",)}
            if self.path == "/api/record":  # not a job: allowed while the arm is busy
                console.record(bool(body.get("on")))
                return self._send(b"{}", "application/json")
            if self.path not in jobs:
                return self.send_error(404)
            try:
                job = jobs[self.path]()
            except (KeyError, ValueError) as error:
                return self.send_error(400, f"bad request: {error}")
            refused = console.submit(job)
            if refused:
                return self.send_error(409, refused)
            self._send(b"{}", "application/json")

        def log_message(self, *args) -> None:
            pass  # the page polls several times a second; keep the terminal quiet

        def _send(self, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    """CLI: start the simulated tabletop and serve the page."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--scene", default=tabletop.DEFAULT_SCENE,
                        help="scene name in scenes/ (e.g. animals) or a .toml path")
    args = parser.parse_args()
    print(f"log: {runlog.start('web')}", flush=True)
    console = Console(tabletop.TabletopSim(tabletop.load_scene(args.scene)))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(console))
    Thread(target=server.serve_forever, daemon=True).start()
    print(f"open http://localhost:{args.port}  (models load in about 30 s)", flush=True)
    try:
        console.run()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
