"""ParaFlex gripper geometry, measured in its upstream MJCF (`make fetch-resources`).

Parallel jaws on a rack and pinion with compliant TPU Fin Ray fins. Grasp frame (URDF link
`tcp`, MJCF site `gripperframe`): z = approach, y = jaw travel. The jaws are commanded by
the left jaw's slide position in metres; the right jaw mirrors it.
"""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from desktop_arm.paths import RESOURCES

MODEL = RESOURCES / "paraflex" / "so101_paraflex.xml"
SITE = "gripperframe"
ACTUATOR = "gripper"  # upstream servo actuator; `scene` swaps it for one in metres
JAW_CLOSED = -0.0017  # slide position at servo angle 0: the fins pressed together (full grip)
JAW_OPEN = 0.025  # slide position at the widest opening
MAX_GAP = 0.050  # widest fin-tip opening, m; each jaw slides half the gap
FIN_TIP_PAST_TCP = 0.0093  # fin tips (narrowest gap) sit this far past `tcp` along approach
FINGER_LENGTH = 0.040  # usable fin length above the grip point: the body must clear the top
MIN_GRIP_Z = 0.003  # lowest grip point above the table: the fin tips must clear it


def spec() -> mujoco.MjSpec:
    """The upstream arm + gripper MJCF as a spec, compilable by MuJoCo 3.12.

    Upstream tags the servos input="pos" (MuJoCo 3.17); the 3.12 library mujoco_ros2_control
    links refuses that tag. It only labels ctrl as a position: gain and bias make the servo.
    Raises FileNotFoundError before `make fetch-resources`.
    """
    if not MODEL.exists():
        raise FileNotFoundError(f"{MODEL} missing; run `make fetch-resources`")
    out = mujoco.MjSpec.from_file(str(MODEL))
    classes = [d.get("class") for d in ET.parse(MODEL).iter("default") if d.get("class")]
    for actuator in [*out.actuators, *(out.find_default(c).actuator for c in classes)]:
        actuator.ctrlspec = 0
    return out


def jaw_position(gap: float) -> float:
    """Left-jaw slide position (m) that opens the fin tips to `gap` metres, clipped to range."""
    return float(np.clip(gap / 2, JAW_CLOSED, JAW_OPEN))


def grip_height(height: float) -> float:
    """Grip-point height (m) above an object's base for an object `height` tall.

    Mid-height, but high enough that the gripper body (FINGER_LENGTH above the grip point,
    30 % margin) clears the object's top.
    """
    return max(MIN_GRIP_Z, height / 2, height - 0.7 * FINGER_LENGTH)
