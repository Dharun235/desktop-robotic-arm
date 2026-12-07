"""Step 1 (survey): depth from wrist-camera colour images taken from known poses.

There is no depth sensor. The arm takes one picture, then one after a small base turn each
way (`base_turn`); the joint angles give every camera pose exactly, so each pair is a
calibrated stereo pair. `pair_heights` rectifies a pair (OpenCV) and matches it with
semi-global block matching (SGBM); `depth_from_views` keeps what both pairs agree on and
returns depth in the first image's pixels, the same form a depth camera gives.

Pixels with no reliable match (a plain table has no texture to match) or an implausible height
are given the table plane's depth: the table is at world z = 0 and the camera pose is known.

Measured on survey views against MuJoCo's true depth (blocks and default scenes, 2026-12-06):
49 % / 76 % of object pixels found, median height error 0.8 / 1.1 mm, 0.22 % / 0.86 % of table
pixels read more than 1.5 mm high (specks; localize.MIN_AREA drops them). Plain faces match
only near edges and texture, so footprints come from fewer pixels. A monocular depth model
(Depth Anything V2 Small, aligned to the table plane) measured 15-29 mm median error.
"""

import warnings

import cv2
import numpy as np

from desktop_arm.frames import Camera

Picture = tuple[np.ndarray, Camera, np.ndarray]  # RGB, camera pose, robot pixels

BASELINE_RATIO = 0.084  # camera shift per metre of camera height: the survey pose's 0.15 rad
# turn (28 mm at 334 mm up). A fixed 0.15 rad swung the close hover view 45 mm and matched
# nothing
MAX_DISPARITY = 320  # px searched at most (SGBM time grows with it)
MARGIN = 0.05  # rectification turns the views slightly: widen the searched range by 5 %
BLOCK = 5  # px matching window
UNIQUENESS = 15  # % margin over the second-best match; 5 -> 15 cut one pair's false bumps
# 0.42 -> 0.32 % (blocks), 1.31 -> 1.14 % (default scene) for 1-4 % less object coverage
LOWEST = -0.01  # m; plausible heights, others are mismatches: localize.MAX_TOP ignores
HIGHEST = 0.10  # m anything higher (it is the arm)
RAISED = 0.0015  # m; pixels above this are part of something standing on the table
CLOSE_PX = 9  # gaps up to this wide between raised pixels count as enclosed
NEED = 2  # pairs that must agree; one pair alone: false table bumps 1.69 % / 3.97 % (blocks /
# default scene) instead of 0.22 % / 0.86 %, coverage 66 % / 90 % instead of 49 % / 76 %
AGREE = 0.003  # m; pairs disagreeing more saw a mismatch or an occlusion halo
FLIP = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes -> OpenCV (x right, y down, z forward)
NO_DISTORTION = np.zeros(5)


def base_turn(camera: Camera, pan_xy: np.ndarray) -> float:
    """Base turn (rad) shifting `camera` by BASELINE_RATIO of its height above the table."""
    radius = float(np.hypot(*(camera.position[:2] - pan_xy)))
    return BASELINE_RATIO * float(camera.position[2]) / radius


def intrinsics(camera: Camera) -> np.ndarray:
    """3x3 pinhole matrix of `camera` (square pixels, centred principal point)."""
    f = camera.height / 2 / np.tan(np.radians(camera.fovy_deg) / 2)
    return np.array([[f, 0, camera.width / 2], [0, f, camera.height / 2], [0, 0, 1.0]])


def plane_depth(camera: Camera, z: float | np.ndarray = 0.0) -> np.ndarray:
    """Depth (m along the view axis) of every pixel's ray where it meets world height z.

    `z` is one height or one per pixel.
    """
    rows, cols = np.indices((camera.height, camera.width))
    size = camera.metres_per_pixel(1.0)
    rays = np.stack([(cols + 0.5 - camera.width / 2) * size,
                     -(rows + 0.5 - camera.height / 2) * size,
                     -np.ones(rows.shape)], axis=-1) @ camera.rotation.T
    with np.errstate(divide="ignore"):
        depth = (z - camera.position[2]) / rays[..., 2]
    return np.where(depth > 0, depth, np.inf)


def depth_from_views(first: Picture, others: list[Picture], need: int = NEED) -> np.ndarray:
    """Depth image (m, float32) of `first`, from stereo pairs with each of `others`.

    A pixel keeps a height only if every pair that measured it agrees within AGREE and at
    least `need` did; the rest gets the table plane, and gaps enclosed by a raised blob are
    filled.
    """
    heights = np.stack([pair_heights(first, other) for other in others])
    counted = np.isfinite(heights).sum(axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels: none measured
        middle = np.nanmedian(heights, axis=0)
        spread = np.nanmax(heights, axis=0) - np.nanmin(heights, axis=0)
    keep = (counted >= min(need, len(others))) & (spread <= AGREE)
    heights = np.where(keep, middle, 0.0)
    return np.where(heights > 0, plane_depth(first[1], _fill_holes(heights)),
                    plane_depth(first[1])).astype(np.float32)


def pair_heights(first: Picture, other: Picture) -> np.ndarray:
    """World height (m) of each pixel of `first` matched in `other`; NaN where unmatched.

    Robot pixels are ignored. `other` may sit beside `first` along the image rows or columns
    (columns are matched transposed).
    """
    (rgb_a, camera_a, robot_a), (rgb_b, camera_b, robot_b) = first, other
    K = intrinsics(camera_a)
    size = (camera_a.width, camera_a.height)
    world_a, world_b = camera_a.rotation @ FLIP, camera_b.rotation @ FLIP
    rotation = world_b.T @ world_a
    shift = world_b.T @ (camera_a.position - camera_b.position)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, NO_DISTORTION, K, NO_DISTORTION, size,
                                                rotation, shift.reshape(3, 1), alpha=1,
                                                flags=cv2.CALIB_ZERO_DISPARITY)
    vertical = abs(P2[1, 3]) > abs(P2[0, 3])  # seen at some hover poses
    rectified = []
    for rgb, robot, R, P in ((rgb_a, robot_a, R1, P1), (rgb_b, robot_b, R2, P2)):
        maps = cv2.initUndistortRectifyMap(K, NO_DISTORTION, R, P, size, cv2.CV_32FC1)
        image = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
        mask = cv2.remap(robot.astype(np.uint8), *maps, cv2.INTER_NEAREST, borderValue=1)
        image[mask.astype(bool)] = 0  # the gripper sits at the same pixels in both: no match
        rectified.append((image, mask.astype(bool)))
    (left, robot_left), (right, _) = rectified
    if vertical:
        left, right = (np.ascontiguousarray(image.transpose(1, 0, 2)) for image in (left, right))
    count = _disparity_range(camera_a, P1[0, 0] * abs(P2[1 if vertical else 0, 3] / P2[0, 0]))
    mirrored = P2[1 if vertical else 0, 3] > 0  # B left of A: mirrored, A is the left one
    if mirrored:
        disparity = match(np.ascontiguousarray(left[:, ::-1]),
                          np.ascontiguousarray(right[:, ::-1]), count)[:, ::-1]
    else:
        disparity = match(left, right, count)
    if vertical:
        disparity = np.ascontiguousarray(disparity.T)
    disparity[robot_left | (disparity <= 0)] = np.nan
    if mirrored:
        disparity = -disparity  # Q counts disparity from B's side
    points = cv2.reprojectImageTo3D(disparity, Q)  # rectified frame, per rectified pixel
    return _heights_in_a(points, K, R1, P1, camera_a)


def match(left: np.ndarray, right: np.ndarray, count: int) -> np.ndarray:
    """Disparity (px, float32) of each `left` pixel in `right`, searched 0..count; <= 0 unmatched.

    Rectified RGB images, `right` seen from the right of `left`.
    """
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=count,
                                    blockSize=BLOCK, P1=24 * BLOCK**2, P2=96 * BLOCK**2,
                                    uniquenessRatio=UNIQUENESS, speckleWindowSize=200,
                                    speckleRange=2, disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_HH)
    return matcher.compute(left, right).astype(np.float32) / 16


def _disparity_range(camera: Camera, focal_baseline: float) -> int:
    """numDisparities reaching HIGHEST as seen by `camera`, searched from 0.

    focal_baseline is the rectified focal length (px) times the baseline (m). Searching from
    0 rather than from the table keeps mismatches on plain table far below it, where
    LOWEST drops them: starting at the table tripled false bumps (1.1 -> 3.7 %). The survey
    pose needs about 75 px; the hover pose, 0.1 m above a toy, over 128.
    """
    near = np.min(plane_depth(camera, HIGHEST))
    count = int(np.ceil(focal_baseline / near * (1 + MARGIN) / 16)) * 16
    return min(count, MAX_DISPARITY)


def _heights_in_a(points: np.ndarray, K: np.ndarray, R1: np.ndarray, P1: np.ndarray,
                  camera: Camera) -> np.ndarray:
    """World heights (m) per pixel of A from rectified-frame points; NaN where unmatched.

    Each pixel of A is looked up where it lands in the rectified image (homography
    P1 R1 K^-1); splatting the other way left every other pixel empty once rectification
    scaled the image.
    """
    rows, cols = np.indices((camera.height, camera.width), dtype=np.float32)
    homography = P1[:, :3] @ R1 @ np.linalg.inv(K)
    pixels = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ homography.T
    lookup = (pixels[..., :2] / pixels[..., 2:]).astype(np.float32)
    rectified = cv2.remap(points.astype(np.float32), lookup[..., 0], lookup[..., 1],
                          cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(np.nan, np.nan, np.nan))
    depth = (rectified @ R1)[..., 2]  # A's frame, OpenCV axes: z is depth along the view
    found = np.isfinite(depth) & (depth > 0)
    heights = camera.to_world(camera.back_project(np.where(found, depth, 1.0)))[..., 2]
    return np.where(found & (heights > LOWEST) & (heights < HIGHEST), heights, np.nan)


def _fill_holes(heights: np.ndarray) -> np.ndarray:
    """Give gaps enclosed by a raised blob the height of the nearest measured pixel.

    Plain faces (a block's top) match only near their edges and texture; the gaps between
    shrank a 30 mm block's footprint enough to refuse stacking on it.
    """
    raised = (heights > RAISED).astype(np.uint8)
    closed = cv2.morphologyEx(raised, cv2.MORPH_CLOSE, np.ones((CLOSE_PX, CLOSE_PX), np.uint8))
    outside = closed.copy()
    cv2.floodFill(outside, None, (0, 0), 2)  # what the border reaches is not enclosed
    holes = (outside != 2) & ~raised.astype(bool)
    if not holes.any():
        return heights
    _, labels = cv2.distanceTransformWithLabels(1 - raised, cv2.DIST_L2, 3,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    sources = np.argwhere(raised == 1)  # label k is the k-th raised pixel in raster order
    nearest = sources[labels[holes] - 1]
    filled = heights.copy()
    filled[holes] = heights[nearest[:, 0], nearest[:, 1]]
    return filled
