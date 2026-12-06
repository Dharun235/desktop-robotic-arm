"""Record a MuJoCo episode to MP4 with ffmpeg; captions go in as soft subtitles.

Use `Recorder.hook` as (part of) an `ArmController.on_step` hook. Frames are taken at
`fps` in simulation time, so the video plays at real speed. Needs `ffmpeg` on PATH.
"""

import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np


class Recorder:
    """Pipe rendered frames from `cameras` (side by side) into an H.264 MP4 at `path`."""

    def __init__(self, model: mujoco.MjModel, path: Path, cameras: tuple[str, ...],
                 size: int = 480, fps: int = 25):
        if shutil.which("ffmpeg") is None:
            raise FileNotFoundError("ffmpeg not found; `brew install ffmpeg`")
        self.path, self.fps, self.cameras = Path(path), fps, cameras
        self.renderer = mujoco.Renderer(model, height=size, width=size)
        self.frames, self.next_time = 0, 0.0
        self.captions: list[tuple[float, str]] = []
        self.last: np.ndarray | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.raw = self.path.with_suffix(".nosubs.mp4")
        width = size * len(cameras)
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{size}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "23", str(self.raw)], stdin=subprocess.PIPE)

    def hook(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Step hook: write a frame whenever `1 / fps` of simulation time has passed."""
        if data.time + 1e-9 < self.next_time:
            return
        self.next_time = data.time + 1 / self.fps
        views = []
        for camera in self.cameras:
            self.renderer.update_scene(data, camera=camera)
            views.append(self.renderer.render())
        self.last = np.hstack(views)
        self._write(self.last)

    def hold(self, seconds: float) -> None:
        """Repeat the last frame (a pause, e.g. to read a caption)."""
        if self.last is not None:
            for _ in range(round(seconds * self.fps)):
                self._write(self.last)

    def caption(self, text: str) -> None:
        """Show `text` from now until the next caption."""
        self.captions.append((self.frames / self.fps, text))

    def close(self) -> Path:
        """Finish the video, mux the captions as a subtitle track; return the MP4 path."""
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        self.renderer.close()
        end = self.frames / self.fps
        srt = self.path.with_suffix(".srt")
        times = [t for t, _ in self.captions[1:]] + [end]
        srt.write_text("".join(
            f"{i}\n{_stamp(start)} --> {_stamp(stop)}\n{text}\n\n"
            for i, ((start, text), stop) in enumerate(zip(self.captions, times, strict=True), 1)))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.raw), "-i",
                        str(srt), "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0",
                        "language=eng", str(self.path)], check=True)
        self.raw.unlink()
        return self.path

    def _write(self, frame: np.ndarray) -> None:
        self.ffmpeg.stdin.write(frame.tobytes())
        self.frames += 1


def _stamp(seconds: float) -> str:
    """SRT timestamp, e.g. 00:01:02,500."""
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
