"""The choosing, served on this computer: models, stereo and `Tabletop` behind a local HTTP API.

Docker runs only the ROS side (`arm_node`, MoveIt, the simulator). Everything that decides
what to move and where runs here, natively, where PyTorch can use the GPU (MPS on a Mac): in
the container, on its CPU next to the simulator, one command took 56-61 s to read and find;
natively 18 s (2026-12-07).

    python -m desktop_arm.chooser          # or: make chooser; then make sim

The node posts JSON to http://host.docker.internal:PORT/<call>; numpy arrays travel as .npy
(no pickle), dataclasses by name from a fixed list. A ValueError (a command that cannot be
done) comes back as HTTP 422 and is raised again in the node. It listens on 127.0.0.1 only.

- /survey   pan_xy, pictures (per pan: first, [others]) -> height map, cloud, image
- /command  text -> goal, image
- /click    xy -> picked object and names (first click) or goal (second click), image
- /ready    -> true once the models are loaded
"""

import argparse
import base64
import dataclasses
import io
import json
import logging
import os
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from desktop_arm import runlog
from desktop_arm.frames import Camera
from desktop_arm.grounding import Goal
from desktop_arm.heightmap import HeightMap
from desktop_arm.localize import Object3D
from desktop_arm.tabletop import Tabletop, view

log = logging.getLogger(__name__)

PORT = 8766
URL = os.environ.get("CHOOSER_URL", f"http://host.docker.internal:{PORT}")
TYPES = {cls.__name__: cls for cls in (Camera, HeightMap, Object3D, Goal)}
CLOUD_STRIDE = 4  # every 4th pixel each way of a survey view goes into the cloud
IMAGE_STRIDE = 3  # the image shows each 960 px view at 320 px
TINT = np.array([60, 220, 90])  # chosen objects' masks in the image
ROBOT_SHADE = 0.35  # the robot's own pixels are darkened this much in the image


def encode(value):
    """`value` as JSON-ready data: arrays as base64 .npy, known dataclasses by name."""
    if isinstance(value, np.ndarray):
        buffer = io.BytesIO()
        np.save(buffer, value, allow_pickle=False)
        return {"npy": base64.b64encode(buffer.getvalue()).decode()}
    if dataclasses.is_dataclass(value) and type(value).__name__ in TYPES:
        return {"type": type(value).__name__, "fields": {
            f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, dict):
        return {"dict": {str(k): encode(v) for k, v in value.items()}}
    if isinstance(value, list | tuple):
        return [encode(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise ValueError(f"cannot send a {type(value).__name__}")


def decode(data):
    """The value `encode` made; only the dataclasses in TYPES are built."""
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    if "npy" in data:
        return np.load(io.BytesIO(base64.b64decode(data["npy"])), allow_pickle=False)
    if "type" in data:
        if data["type"] not in TYPES:
            raise ValueError(f"unknown type {data['type']!r}")
        fields = {k: decode(v) for k, v in data["fields"].items()}
        return TYPES[data["type"]](**{k: tuple(v) if isinstance(v, list) else v
                                      for k, v in fields.items()})
    return {k: decode(v) for k, v in data["dict"].items()}


def image(views, marked: list[tuple[int, np.ndarray, str]]) -> np.ndarray:
    """The survey views side by side (RGB), the robot darkened, `marked` masks tinted."""
    import cv2

    tiles = []
    for index, shown in enumerate(views):
        tile = shown.rgb.astype(np.float32)
        tile[shown.robot] *= ROBOT_SHADE
        mine = [(pixels, label) for at, pixels, label in marked if at == index]
        for pixels, _ in mine:
            tile[pixels[:, 0], pixels[:, 1]] = 0.4 * tile[pixels[:, 0], pixels[:, 1]] + 0.6 * TINT
        tile = np.ascontiguousarray(tile[::IMAGE_STRIDE, ::IMAGE_STRIDE].astype(np.uint8))
        for pixels, label in mine:  # OpenCV 5 draws on 8-bit images only
            corner = pixels.min(axis=0) // IMAGE_STRIDE
            cv2.putText(tile, label, (int(corner[1]), max(int(corner[0]) - 3, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(tile)
    return np.ascontiguousarray(np.concatenate(tiles, axis=1))


def cloud(views) -> tuple[np.ndarray, np.ndarray]:
    """The views' stereo points in the world frame (N, 3 float32) and their colours (N, 3)."""
    points, colours = [], []
    for shown in views:
        keep = ~shown.robot[::CLOUD_STRIDE, ::CLOUD_STRIDE]
        world = shown.camera.to_world(shown.camera.back_project(shown.depth))
        points.append(world[::CLOUD_STRIDE, ::CLOUD_STRIDE][keep])
        colours.append(shown.rgb[::CLOUD_STRIDE, ::CLOUD_STRIDE][keep])
    xyz, rgb = np.concatenate(points).astype(np.float32), np.concatenate(colours)
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite], rgb[finite]


class Chooser:
    """`Tabletop` with the click state: the first click picks the object, the next its place."""

    def __init__(self, table: Tabletop):
        self.table = table
        self.picked: Object3D | None = None

    def survey(self, pan_xy, pictures) -> dict:
        """Stereo views from the pictures, then the height map; returns it, cloud and image."""
        self.table.pan_xy = np.asarray(pan_xy, float)
        self.table.survey([view(first, others) for first, others in pictures])
        self.picked = None
        xyz, rgb = cloud(self.table.views)
        return {"hmap": self.table.hmap, "xyz": xyz, "rgb": rgb,
                "image": image(self.table.views, [])}

    def command(self, text: str) -> dict:
        """Ground a typed command; ValueError if it cannot be done."""
        log.info("command: %s", text)
        goal = self.table.plan(text)
        return {"goal": goal, "image": image(self.table.views, self.table.marked)}

    def click(self, xy) -> dict:
        """A click at world `xy`: pick the object, or (second click) plan where it goes."""
        if self.picked is None:
            chosen = self.table.select_at(xy)
            if chosen is None:
                raise ValueError("that is bare table; click an object first")
            self.picked, names = chosen
            marked = [(*self.table.clicked[self.picked], self.picked.label)]
            return {"picked": self.picked, "names": names[:3], "goal": None,
                    "image": image(self.table.views, marked)}
        target = self.table.select_at(xy)
        obj, self.picked = self.picked, None
        goal = self.table.plan_clicked(obj, target[0] if target else None,
                                       None if target else tuple(xy))
        return {"picked": None, "names": [], "goal": goal,
                "image": image(self.table.views, self.table.marked)}


def serve(chooser: Chooser, port: int = PORT) -> HTTPServer:
    """An HTTP server on 127.0.0.1:`port` for `chooser` (call `serve_forever` on it)."""
    calls = {"survey": chooser.survey, "command": chooser.command, "click": chooser.click}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server's name)
            self._reply(200, True) if self.path == "/ready" else self._reply(404, "no such call")

        def do_POST(self):  # noqa: N802
            call = calls.get(self.path.strip("/"))
            if call is None:
                return self._reply(404, "no such call")
            arguments = decode(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            try:
                self._reply(200, call(**arguments))
            except ValueError as error:
                log.warning("refused: %s", error)
                self._reply(422, str(error))
            except Exception as error:  # a bug: report it to the node, keep serving
                log.exception("failed")
                self._reply(500, f"{type(error).__name__}: {error}")

        def _reply(self, code: int, value) -> None:
            body = json.dumps(encode(value)).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002 (http.server's name)
            log.debug(format, *args)

    return HTTPServer(("127.0.0.1", port), Handler)


class Client:
    """The node's side: calls the chooser; a refusal raises ValueError with its reason."""

    def __init__(self, url: str = URL):
        self.url = url.rstrip("/")

    def wait(self, on_wait=None, every: float = 5.0) -> None:
        """Block until the chooser answers /ready; `on_wait()` each `every` s until then."""
        while True:
            try:
                with urllib.request.urlopen(f"{self.url}/ready", timeout=2):
                    return
            except OSError:
                if on_wait is not None:
                    on_wait()
                time.sleep(every)

    def survey(self, pan_xy, pictures) -> dict:
        """See `Chooser.survey`."""
        return self._post("survey", pan_xy=pan_xy, pictures=pictures)

    def command(self, text: str) -> dict:
        """See `Chooser.command`."""
        return self._post("command", text=text)

    def click(self, xy) -> dict:
        """See `Chooser.click`."""
        return self._post("click", xy=xy)

    def _post(self, call: str, **arguments) -> dict:
        body = json.dumps(encode(arguments)).encode()
        request = urllib.request.Request(f"{self.url}/{call}", body,
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return decode(json.loads(response.read()))
        except urllib.error.HTTPError as error:
            reason = decode(json.loads(error.read()))
            if error.code == 422:
                raise ValueError(reason) from None
            raise RuntimeError(f"chooser: {reason}") from None


def main() -> int:
    """Load the models and serve until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    print(f"log: {runlog.start('chooser')}", flush=True)
    table = Tabletop(np.zeros(2))
    print("loading models...", flush=True)
    table.load_models()
    server = serve(Chooser(table), args.port)
    print(f"ready on http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
