"""Lightweight 4-joint arm picks an orange block and places it on a 3x3 grid cell.

Fast toy model (`sim/scene.xml`, no fetched resources) for controller iteration and CI.
Run: `python -m desktop_arm.block_demo --cell b2 --camera`. Exit code 1 when the episode
fails its acceptance checks (both pads in contact, lifted, placed within 18 mm).
"""

import argparse
from contextlib import nullcontext
from math import acos, atan2, cos, hypot, radians, sin, tan
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import numpy as np

from desktop_arm.sim import REPO_ROOT, render, save_ppm

SCENE = REPO_ROOT / "sim" / "scene.xml"
CELLS = tuple(f"{row}{column}" for row in "abc" for column in "123")


def arm_target(x: float, y: float, z: float, closed: bool = False) -> np.ndarray:
    """Elbow-up IK, wrist horizontal: 6 actuator targets. Raises ValueError if unreachable."""
    upper, lower = .19, .17
    radius, height = hypot(x, y), z - .105
    elbow_cos = (radius**2 + height**2 - upper**2 - lower**2) / (2 * upper * lower)
    if not -1 <= elbow_cos <= 1:
        raise ValueError(f"Unreachable wrist target {(x, y, z)}")
    elbow = -acos(elbow_cos)
    shoulder = atan2(height, radius) - atan2(lower * sin(elbow), upper + lower * cos(elbow))
    grip = .035 if closed else 0.
    return np.array([atan2(y, x), shoulder, elbow, -shoulder - elbow, grip, grip])


def locate_block(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float]:
    """World xy of the block: orange-mask centroid projected onto its known top plane."""
    camera = model.camera("overhead")
    width, height = 400, 400
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(data, camera="overhead")
        rgb = renderer.render()
    red, green, blue = np.moveaxis(rgb, -1, 0).astype(np.int16)
    rows, columns = np.where((red > 90) & (red > 1.7 * green) & (red > 1.7 * blue))
    if len(rows) < 10:
        raise RuntimeError("Orange block is missing from the overhead image")
    meters_per_pixel = 2 * (camera.pos[2] - .036) * tan(radians(camera.fovy[0]) / 2) / height
    return (
        camera.pos[0] + (columns.mean() + .5 - width / 2) * meters_per_pixel,
        camera.pos[1] - (rows.mean() + .5 - height / 2) * meters_per_pixel,
    )


def pad_contact(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return contact-force magnitudes between block and each jaw pad."""
    block_id = model.geom("block_geom").id
    pad_ids = [model.geom("left_pad").id, model.geom("right_pad").id]
    readings = np.zeros(2)
    force = np.zeros(6)
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        if block_id not in (contact.geom1, contact.geom2):
            continue
        pad_id = contact.geom2 if contact.geom1 == block_id else contact.geom1
        if pad_id in pad_ids:
            mujoco.mj_contactForce(model, data, contact_index, force)
            readings[pad_ids.index(pad_id)] = np.linalg.norm(force[:3])
    return readings


def run_episode(cell: str, use_camera: bool, show_viewer: bool,
                frame_path: Path | None = None) -> bool:
    """Pick the block, place it on `cell`, print the measurements; True on pass.

    `use_camera` locates the block from the overhead RGB frame instead of ground truth.
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    home = arm_target(.20, .0, .19)
    data.qpos[:6] = data.ctrl[:] = home
    mujoco.mj_forward(model, data)
    if show_viewer:
        from mujoco import viewer

        session = viewer.launch_passive(model, data)
    else:
        session = nullcontext()

    with session as window:
        def move(target, seconds):
            initial = data.ctrl.copy()
            steps = round(seconds / dt)
            start = perf_counter()
            for step in range(1, steps + 1):
                if window and not window.is_running():
                    raise InterruptedError("Viewer closed before the episode finished")
                progress = step / steps
                blend = progress**2 * (3 - 2 * progress)
                data.ctrl[:] = initial + blend * (target - initial)
                mujoco.mj_step(model, data)
                if window and (step % 10 == 0 or step == steps):
                    window.sync()
                    sleep(max(0., start + step * dt - perf_counter()))

        move(home, .4)
        source = locate_block(model, data) if use_camera else data.body("block").xpos[:2].copy()
        destination = data.site(cell).xpos[:2].copy()
        above, down = .17, .073
        move(arm_target(*source, above), 1.0)
        move(arm_target(*source, down), 1.0)
        move(arm_target(*source, down, closed=True), .45)
        contacts = pad_contact(model, data)
        grasped = bool(np.all(contacts > 0))
        move(arm_target(*source, above, closed=True), .85)
        lifted = data.body("block").xpos[2] > .075
        move(arm_target(*destination, above, closed=True), 1.5)
        move(arm_target(*destination, down, closed=True), .9)
        move(arm_target(*destination, down), .45)
        move(arm_target(*destination, above), .8)
        move(home, 1.0)

    x, y, z = data.body("block").xpos
    error = hypot(x - destination[0], y - destination[1])
    success = grasped and lifted and error < .018 and .014 < z < .024
    if frame_path is not None:
        save_ppm(frame_path, render(model, data, ("overhead",)))
    print(f"{'PASS' if success else 'FAIL'} {cell.upper()}: "
          f"grasped={grasped}, contacts={contacts.tolist()}, lifted={lifted}, "
          f"position error={error * 1000:.1f} mm, height={z * 1000:.1f} mm")
    return success


def main() -> int:
    """CLI: run one episode; exit code 0 on pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, default="b2")
    parser.add_argument("--camera", action="store_true", help="Locate the block from simulated RGB")
    parser.add_argument("--viewer", action="store_true", help="Play the episode in real time")
    parser.add_argument("--save-frame", type=Path, help="Save final overhead frame as PPM")
    args = parser.parse_args()
    return 0 if run_episode(args.cell, args.camera, args.viewer, args.save_frame) else 1


if __name__ == "__main__":
    raise SystemExit(main())
