"""ParaFlex gripper geometry, measured in its upstream MJCF (`make fetch-resources`).

Parallel jaws on a rack and pinion with compliant TPU Fin Ray fins. Site `gripperframe`:
z = approach, y = jaw travel.
"""

import mujoco
import numpy as np

from desktop_arm.sim import RESOURCES

MODEL = RESOURCES / "paraflex" / "so101_paraflex.xml"
SITE = "gripperframe"
ACTUATOR = "gripper"
SERVO_MIN, SERVO_MAX = 0.0, 2.30251  # servo angle (rad); 0 = fin tips touch (full grip)
PINION_RADIUS = 0.0116  # jaw travel per servo radian, each side (ParaFlex model README)
JAW_AT_CLOSED = -0.0017  # each jaw's slide position at servo angle 0 (fins pre-loaded)
FIN_TIP_PAST_TCP = 0.0093  # fin tips (narrowest gap) sit this far past the site along approach
MAX_GAP = 0.050  # widest fin-tip opening, m
JAW_BODIES = ("paraflex_left", "paraflex_right")  # body-name prefixes of the two jaws


def servo_angle(gap: float) -> float:
    """Servo angle that opens the fin tips to `gap` metres (0 = full grip), clipped to range."""
    return float(np.clip((gap / 2 - JAW_AT_CLOSED) / PINION_RADIUS, SERVO_MIN, SERVO_MAX))


def jaw_contacts(model: mujoco.MjModel, data: mujoco.MjData, body_id: int) -> int:
    """Count jaws (0, 1 or 2) currently touching body `body_id`."""
    touching = set()
    for contact in data.contact[: data.ncon]:
        bodies = {model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]}
        if body_id not in bodies:
            continue
        for other in bodies - {body_id}:
            name = model.body(other).name
            touching |= {jaw for jaw in JAW_BODIES if name.startswith(jaw)}
    return len(touching)
