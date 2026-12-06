"""SO-101 with the ParaFlex gripper moves Staunton chess pieces on a 25 mm-square board.

Builds the scene in code from the ParaFlex SO-101 MJCF (parallel jaws, Fin Ray TPU fins;
`make fetch-resources`), a standard 8x8 board, and lathe-modelled Staunton pieces (visual
mesh + primitive collision shapes) placed from a FEN. A move such as `e2e4` is executed with
top-down grasps: damped least-squares IK on the fin-tip midpoint, jaws closing along a board
diagonal so the fins pass between neighbouring pieces. Near ranks lean the approach outward
(fins level, closing across the lean) so the gripper body clears the shoulder link.

Failure behavior: IK that cannot reach a waypoint raises `ValueError`; a move that drops,
tips, or misplaces the piece, or knocks a neighbour, returns `MoveResult.success == False`.
"""

import argparse
from dataclasses import dataclass
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from desktop_arm import paraflex
from desktop_arm.ik import self_collides
from desktop_arm.sim import (
    SO101_JOINTS,
    SO101_PARK,
    ArmController,
    add_tabletop,
    render,
    save_ppm,
    viewer_hook,
)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
SQUARE = 0.025
BOARD_GAP = 0.095  # riser front to rank 1; nearer squares fold the wrist into the shoulder
BOARD_TOP = 0.004
KING_HEIGHT = 0.042
JAW_CLEARANCE = 0.008  # total free space around the piece while descending
PIECE_FRICTION = (1.2, 0.02, 0.002)  # felt-free boxwood on TPU fins
LIGHT, DARK = (0.93, 0.86, 0.70, 1), (0.52, 0.34, 0.20, 1)
WHITE, BLACK = (0.94, 0.90, 0.80, 1), (0.13, 0.11, 0.10, 1)


@dataclass(frozen=True)
class PieceShape:
    """Staunton proportions, all as fractions.

    height: of the king height. profile: (radius, height) points; radii are rescaled so the
    base diameter is `base` of a square, heights are fractions of the piece height.
    grasp: fin-tip height as a fraction of the piece height (the tips do the gripping).
    """

    height: float
    profile: tuple[tuple[float, float], ...]
    grasp: float
    base: float

    @property
    def size(self) -> tuple[float, float]:
        """(radius scale, height) in metres: profile radius r maps to r * radius scale."""
        return self.base * SQUARE / 2 / self.profile[0][0], self.height * KING_HEIGHT


def _profile(*points: tuple[float, float]) -> tuple[tuple[float, float], ...]:
    """Readable constructor for a lathe profile."""
    return points


SHAPES = {
    "p": PieceShape(0.52, _profile((.32, 0), (.32, .08), (.24, .14), (.24, .2), (.14, .3),
                                   (.10, .55), (.17, .62), (.10, .68), (.19, .82), (0, 1)),
                    .5, .56),
    "r": PieceShape(0.60, _profile((.36, 0), (.36, .08), (.28, .14), (.26, .2), (.20, .3),
                                   (.18, .7), (.26, .76), (.26, 1), (0, 1)), .55, .64),
    "n": PieceShape(0.67, _profile((.36, 0), (.36, .08), (.28, .14), (.27, .2), (.20, .3),
                                   (.17, .5), (0, .5)), .72, .64),
    "b": PieceShape(0.76, _profile((.36, 0), (.36, .07), (.27, .12), (.26, .17), (.15, .28),
                                   (.10, .55), (.18, .6), (.10, .66), (.16, .8), (.08, .95),
                                   (0, 1)), .5, .64),
    "q": PieceShape(0.90, _profile((.40, 0), (.40, .06), (.31, .11), (.30, .16), (.16, .27),
                                   (.11, .62), (.21, .68), (.13, .73), (.22, .9), (.12, .95),
                                   (0, 1)), .5, .70),
    "k": PieceShape(1.00, _profile((.42, 0), (.42, .06), (.32, .11), (.31, .16), (.17, .27),
                                   (.12, .62), (.22, .68), (.14, .73), (.20, .86), (.08, .88),
                                   (0, .9)), .5, .72),
}


@dataclass(frozen=True)
class MoveResult:
    """Outcome of one executed move with the acceptance measurements."""

    success: bool
    grasped: bool
    lifted: bool
    error_mm: float
    upright: bool
    neighbour_shift_mm: float


def parse_fen(fen: str) -> dict[str, str]:
    """Map square names (e.g. 'e2') to piece letters from a FEN placement field."""
    board: dict[str, str] = {}
    for rank_index, row in enumerate(fen.split()[0].split("/")):
        file_index = 0
        for char in row:
            if char.isdigit():
                file_index += int(char)
                continue
            board[f"{'abcdefgh'[file_index]}{8 - rank_index}"] = char
            file_index += 1
    if len(fen.split()[0].split("/")) != 8:
        raise ValueError(f"FEN placement needs 8 ranks: {fen}")
    return board


def square_center(square: str) -> np.ndarray:
    """World XY of a square centre. White sits at the arm; rank 1 is nearest, a-file at +y."""
    file_index, rank_index = "abcdefgh".index(square[0]), int(square[1]) - 1
    return np.array([BOARD_GAP + (rank_index + 0.5) * SQUARE, (3.5 - file_index) * SQUARE])


def lathe(profile: tuple[tuple[float, float], ...], radius: float, height: float, segments=28):
    """Revolve a (radius, height) fraction profile into flat vertex and face lists."""
    angles = np.linspace(0, 2 * pi, segments, endpoint=False)
    verts = [(0.0, 0.0, 0.0)]
    for r, z in profile:
        verts += [(r * radius * cos(a), r * radius * sin(a), z * height) for a in angles]
    top = len(verts)
    verts.append((0.0, 0.0, profile[-1][1] * height))
    faces = [(0, 1 + (i + 1) % segments, 1 + i) for i in range(segments)]
    for ring in range(len(profile) - 1):
        low, high = 1 + ring * segments, 1 + (ring + 1) * segments
        for i in range(segments):
            j = (i + 1) % segments
            faces += [(low + i, low + j, high + j), (low + i, high + j, high + i)]
    last = 1 + (len(profile) - 1) * segments
    faces += [(top, last + i, last + (i + 1) % segments) for i in range(segments)]
    return np.ravel(verts).tolist(), np.ravel(faces).tolist()


def add_piece(spec: mujoco.MjSpec, name: str, letter: str, xy, z: float = BOARD_TOP) -> None:
    """Add a free Staunton piece `letter` (upper case = white) standing at (x, y, z)."""
    shape = SHAPES[letter.lower()]
    radius, height = shape.size
    color = WHITE if letter.isupper() else BLACK
    mesh_name = f"piece_{letter.lower()}"
    if spec.mesh(mesh_name) is None:
        verts, faces = lathe(shape.profile, radius, height)
        spec.add_mesh(name=mesh_name, uservert=verts, userface=faces)
    body = spec.worldbody.add_body(name=name, pos=[xy[0], xy[1], z])
    body.add_freejoint()
    visual = dict(contype=0, conaffinity=0, group=2, density=0, rgba=color)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, **visual)
    profile = shape.profile
    base_r, waist_r = profile[0][0] * radius, min(r for r, _ in profile[3:-1]) * radius
    solid = dict(friction=list(PIECE_FRICTION), condim=4, density=1400, rgba=[0, 0, 0, 0])
    body.add_geom(name=f"{name}_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[base_r, 0.1 * height], pos=[0, 0, 0.1 * height], **solid)
    top = profile[-1][1]  # knights end at the neck; the head box covers the rest
    body.add_geom(name=f"{name}_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[waist_r * 1.15, (top - 0.24) / 2 * height],
                  pos=[0, 0, (top + 0.2) / 2 * height], **solid)
    if letter.lower() == "n":
        half_width = KNIGHT_HEAD_HALF_WIDTH * height
        head = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.32 * height, half_width, 0.2 * height],
                    pos=[0.08 * height, 0, 0.72 * height],
                    quat=[cos(-0.3), 0, sin(-0.3), 0])
        body.add_geom(**head, contype=0, conaffinity=0, group=2, density=0, rgba=color)
        body.add_geom(**head, friction=list(PIECE_FRICTION), density=1400, rgba=[0, 0, 0, 0])
        body.quat = [cos(pi / 4), 0, 0, sin(pi / 4) * (1 if letter.isupper() else -1)]


def build_model(fen: str = START_FEN) -> mujoco.MjModel:
    """Compile SO-101 + board + pieces. Raises FileNotFoundError without fetched resources."""
    if not paraflex.MODEL.exists():
        raise FileNotFoundError(f"{paraflex.MODEL} missing; run `make fetch-resources`")
    spec = mujoco.MjSpec.from_file(str(paraflex.MODEL))
    add_tabletop(spec, "base", SO101_JOINTS[0])
    world = spec.worldbody
    center_x = BOARD_GAP + 4 * SQUARE
    world.add_geom(name="board_frame", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[4.4 * SQUARE, 4.4 * SQUARE, BOARD_TOP / 2],
                   pos=[center_x, 0, BOARD_TOP / 2], rgba=[0.30, 0.18, 0.10, 1],
                   friction=[0.6, 0.01, 0.001])
    for file_index in range(8):
        for rank_index in range(8):
            square = f"{'abcdefgh'[file_index]}{rank_index + 1}"
            x, y = square_center(square)
            world.add_geom(name=f"sq_{square}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=[SQUARE / 2, SQUARE / 2, 0.0002], pos=[x, y, BOARD_TOP],
                           rgba=DARK if (file_index + rank_index) % 2 == 0 else LIGHT,
                           contype=0, conaffinity=0)
    world.add_camera(name="overhead", pos=[center_x, 0, 0.5], fovy=32)
    world.add_camera(name="side", pos=[center_x + 0.42, -0.42, 0.40],
                     xyaxes=[0.7, 0.7, 0, -0.45, 0.45, 0.77])
    for square, letter in parse_fen(fen).items():
        add_piece(spec, f"piece_{square}", letter, square_center(square))
    return spec.compile()


# Approach lean (radians) tried in order; near ranks need the gripper leaned outward so its
# body clears the shoulder link (squares closer than ~0.14 m from the base).
TILTS = tuple(np.radians(t) for t in (0, 10, 20, 30, 35))
# Jaws are symmetric, so +d and -d grip alike; the order only matters as IK fallback.
DIAGONALS = tuple(np.array([x, y, 0.0]) / np.sqrt(2)
                  for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1)))
KNIGHT_HEAD_HALF_WIDTH = 0.12  # fraction of knight height; head box narrow side


def closing_axes(letter: str) -> tuple[np.ndarray, ...]:
    """Candidate jaw travel directions for a vertical grasp of `letter`.

    Round pieces close along a board diagonal to slip between neighbours. Knights close
    across the narrow sides of the head, along the rank line.
    """
    if letter.lower() != "n":
        return DIAGONALS
    return (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))


def clear_radius(letter: str) -> float:
    """Widest piece radius the open fins pass while descending to the grasp height, metres."""
    shape = SHAPES[letter.lower()]
    radius, height = shape.size
    if letter.lower() == "n":
        return KNIGHT_HEAD_HALF_WIDTH * height
    return max(r for r, h in shape.profile if h >= shape.grasp) * radius


def grip_open(letter: str) -> float:
    """ParaFlex servo angle opening the fin tips just wide enough for the piece plus clearance."""
    return paraflex.servo_angle(2 * clear_radius(letter) + JAW_CLEARANCE)


def run_move(move: str, fen: str = START_FEN, show_viewer: bool = False,
             frame_path: Path | None = None) -> MoveResult:
    """Execute one UCI-style move (e.g. 'e2e4') and measure grasp and placement.

    Raises ValueError for an empty source, a capture, or an unreachable square.
    """
    source, destination = move[:2], move[2:4]
    board = parse_fen(fen)
    if source not in board:
        raise ValueError(f"No piece on {source}")
    if destination in board:
        raise ValueError("Captures are not supported yet; destination must be empty")
    letter = board[source]
    model = build_model(fen)
    data = mujoco.MjData(model)
    shape = SHAPES[letter.lower()]
    grasp_z = BOARD_TOP + shape.grasp * shape.height * KING_HEIGHT  # fin-tip height
    tallest = BOARD_TOP + max(SHAPES[p.lower()].height for p in board.values()) * KING_HEIGHT
    carry_drop = grasp_z - BOARD_TOP
    piece = model.body(f"piece_{source}").id
    others = [model.body(f"piece_{sq}").id for sq in board if sq != source]
    opened = grip_open(letter)
    window = None
    if show_viewer:
        from mujoco import viewer

        window = viewer.launch_passive(model, data)
    arm = ArmController(model, data, SO101_JOINTS, paraflex.ACTUATOR, paraflex.SITE,
                        paraflex.FIN_TIP_PAST_TCP, viewer_hook(window) if window else None)
    arm.place_at(SO101_PARK, opened)
    arm.settle(300)
    start_xy = {b: data.xpos[b][:2].copy() for b in others}
    pan_xy = data.xanchor[model.joint(SO101_JOINTS[0]).id][:2].copy()

    def collides(joints: np.ndarray) -> bool:
        return self_collides(model, joints, SO101_JOINTS, "base", ("fin_tip",))

    def waypoint(square: str, z: float, reference: np.ndarray) -> np.ndarray:
        """IK putting the fin tips over `square` at height z, nearest `reference`.

        Takes the smallest lean that works. Leaned grasps close across the lean so both
        fins stay level; nearest-reference choice keeps the wrist from spinning (and
        sweeping the fins) between neighbouring waypoints.
        """
        center = np.array([*square_center(square), z])
        radial = center[:2] - pan_xy
        level = np.array([-radial[1], radial[0], 0.0]) / np.linalg.norm(radial)

        def axes(tilt: float) -> tuple[np.ndarray, ...]:
            if tilt > 0 and letter.lower() != "n":
                return (level, -level)
            return closing_axes(letter)

        return arm.solve(center, axes, TILTS, reference, reject=collides)

    def poses(square: str, low_z: float, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(grasp-level pose, highest collision-free carry pose) over `square`.

        The carry pose is solved nearest the grasp pose, so descending only moves the arm
        in its plane.
        """
        low = waypoint(square, low_z, reference)
        for clearance in np.arange(tallest + 0.012, grasp_z + 0.015, -0.004):
            try:
                return low, waypoint(square, clearance + carry_drop, low)
            except ValueError:
                continue
        raise ValueError(f"No collision-free carry height over {square}")

    try:
        pick, above_src = poses(source, grasp_z, SO101_PARK)
        place, above_dst = poses(destination, grasp_z + 0.002, above_src)
        arm.move(above_src, opened, 1.2)
        arm.move(pick, opened, 1.0)
        arm.move(pick, paraflex.SERVO_MIN, 0.6)
        grasped = paraflex.jaw_contacts(model, data, piece) == 2
        arm.move(above_src, paraflex.SERVO_MIN, 1.0)
        lifted = bool(data.xpos[piece][2] > BOARD_TOP + 0.01)
        arm.move(above_dst, paraflex.SERVO_MIN, 1.4)
        arm.move(place, paraflex.SERVO_MIN, 1.0)
        arm.move(place, opened, 0.6)
        arm.move(above_dst, opened, 0.6)
        arm.move(SO101_PARK, opened, 1.0)
    finally:
        if window is not None:
            window.close()

    final = data.xpos[piece]
    error = float(np.hypot(*(final[:2] - square_center(destination)))) * 1000
    upright = bool(data.xmat[piece].reshape(3, 3)[2, 2] > 0.95 and final[2] < BOARD_TOP + 0.003)
    shift = max(float(np.hypot(*(data.xpos[b][:2] - start_xy[b]))) for b in others) * 1000
    if frame_path is not None:
        save_ppm(frame_path, render(model, data, ("overhead", "side")))
    success = grasped and lifted and upright and error < 6 and shift < 3
    return MoveResult(success, grasped, lifted, round(error, 1), upright, round(shift, 1))


def main() -> int:
    """CLI: run one move and print the acceptance result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--move", default="e2e4", help="UCI move without capture, e.g. g1f3")
    parser.add_argument("--fen", default=START_FEN)
    parser.add_argument("--viewer", action="store_true", help="watch live (needs mjpython)")
    parser.add_argument("--save-frame", type=Path, help="save overhead+side PPM after the move")
    args = parser.parse_args()
    result = run_move(args.move, args.fen, args.viewer, args.save_frame)
    print(f"{'PASS' if result.success else 'FAIL'} {args.move}: {result}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
