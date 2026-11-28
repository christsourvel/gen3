"""Pose conventions for a Gen3 with a Robotiq 2F-85.

A pose is [x, y, z, theta_x, theta_y, theta_z]: metres and degrees, x-y-z
extrinsic angles (R = Rz Ry Rx), the convention the Kortex API reports and takes.

Callers think in the **grip point**, between the fingertips. The arm thinks in its
tool frame. With no tool set in the Kinova Web App, the tool frame is the flange
(kortex_description's end_effector_link): its z points out of the bracelet, the
fingertips lie ``tcp_offset`` along it, and the fingers close along its x (as
kortex_description mounts the 2F-85 and 2F-140; checked on the lab's arm with a
2F-140, 2026-11-24, by a pick and by the wrist camera's view of the fingers). So
for any orientation R:

    flange position = grip point - R @ [0, 0, tcp_offset],  same angles.

If the Robotiq is set as the tool in the Web App, the arm already reports the grip
point: pass tcp_offset=0.

**Fingers down**, closing across ``yaw`` (rad, from the base's x axis): the
fingers then close along yaw - 90 deg, at right angles to yaw:

    angles = (180, 0, yaw - 90) degrees,

which makes the flange sit tcp_offset straight above the grip point. These come
from the arm model (the diploma thesis checked them against its MuJoCo model
in four poses); on the real arm they are still to be checked.
"""

import math
from typing import Sequence, Tuple

import numpy as np

# m from the flange to the grip point, the fingertips closed all the way: Robotiq's
# tool centre point for the lab's 2F-140 with Robotiq's coupling (the manual's table
# 6.2.3; gen3.gripper). The simulation measures its own from its model.
TCP_OFFSET = 0.244
YAW_OFFSET_DEG = -90.0      # the flange's x, along which the fingers close, lies a quarter turn back from the yaw


def rotation(theta_deg: Sequence[float]) -> np.ndarray:
    """The rotation of x-y-z extrinsic angles in degrees: Rz Ry Rx."""
    x, y, z = (math.radians(t) for t in theta_deg)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), \
        math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def angles(r: np.ndarray) -> list:
    """The x-y-z extrinsic angles (deg) of a rotation: rotation()'s inverse. At
    theta_y = +-90 (gimbal lock) theta_x is taken as 0."""
    r = np.asarray(r, dtype=float)
    theta_y = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    if abs(r[2, 0]) < 1 - 1e-9:
        theta_x, theta_z = math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])
    else:
        theta_x, theta_z = 0.0, math.atan2(-r[0, 1], r[1, 1])
    return [math.degrees(theta_x), math.degrees(theta_y), math.degrees(theta_z)]


def wrap_deg(angle: float) -> float:
    """Into [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def fingers_down(yaw: float, yaw_offset_deg: float = YAW_OFFSET_DEG) -> Tuple[float, float, float]:
    """Angles (deg) for the fingers pointing down and closing across ``yaw`` (rad)."""
    return (180.0, 0.0, wrap_deg(math.degrees(yaw) + yaw_offset_deg))


def flange_from_grip(pose: Sequence[float], tcp_offset: float = TCP_OFFSET) -> list:
    """A grip-point pose -> the flange pose that puts the grip point there."""
    p, theta = np.asarray(pose[:3], dtype=float), list(pose[3:6])
    at = p - rotation(theta) @ [0.0, 0.0, tcp_offset]
    return [*at.tolist(), *theta]


def grip_from_flange(pose: Sequence[float], tcp_offset: float = TCP_OFFSET) -> list:
    """A flange pose (as the arm reports it) -> where the grip point is."""
    p, theta = np.asarray(pose[:3], dtype=float), list(pose[3:6])
    at = p + rotation(theta) @ [0.0, 0.0, tcp_offset]
    return [*at.tolist(), *theta]


def joint_degrees(radians: Sequence[float]) -> list:
    """Joint angles as the arm takes them: degrees, from 0 to 360."""
    return [math.degrees(q) % 360.0 for q in radians]
