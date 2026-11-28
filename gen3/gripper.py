"""The Robotiq gripper's fingertips: how high they are at each opening.

The 2F-140's fingers swing on a linkage that carries the fingertips down as they
close: 23.5 mm from fully open to closed (Robotiq's manual, figures 6-3 and 6-4:
209.8 mm from the gripper's base open, 233.3 mm closed). gen3's grip point is
Robotiq's tool centre point, the fingertips with the fingers **closed** (244.0 mm
from the robot's flange with Robotiq's coupling, the manual's table 6.2.3; pass the
lab's own length as the server's --tcp-offset). At any other opening the
fingertips are higher than the grip point by ``rise(width)``: a grasp that wants
the fingertips at some height once closed on an object of that width puts the
grip point ``rise(width)`` lower. Going down with the fingers open, the
fingertips are then higher still, so the way down is clear.

The rise comes from the linkage in Robotiq's own description (ros2_robotiq_gripper,
robotiq_description/urdf/robotiq_2f_140_macro.urdf.xacro: its joint origins and
mimic ratios), computed here: it gives 23.7 mm open to closed, against the
manual's 23.5. Its pads, plain boxes, open to 128.5 mm, not the real fingertips'
140: the opening is taken as a fraction of the stroke.
"""

import math
from typing import Dict

import numpy as np

# The lab's gripper (2026-11-24: 14 cm between the pads, open).
DEFAULT = "2f140"


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p), math.sin(p),
                              math.cos(y), math.sin(y))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _about(axis, q):
    a = np.asarray(axis, dtype=float)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k


def _frame(xyz, r=None):
    m = np.eye(4)
    m[:3, :3] = np.eye(3) if r is None else r
    m[:3, 3] = xyz
    return m


def _pad_2f140(f: float) -> np.ndarray:
    """The left pad's frame in the gripper's base frame, the driving joint
    (finger_joint) at ``f`` rad (0 open, 0.7 closed): the URDF's chain."""
    a = _frame([0, -0.030601, 0.054905], _rpy(2.2957963267948966, 0, 0)) @ \
        _frame([0, 0, 0], _about([-1, 0, 0], f))
    a = a @ _frame([0, 0.01821998610742, 0.0260018192872234])
    a = a @ _frame([0, 0.0817554015893473, -0.0282203446692936], _rpy(-0.725, 0, 0)) @ \
        _frame([0, 0, 0], _about([1, 0, 0], f))                  # mimic: +f, keeps the pad upright
    return a @ _frame([0, 0.0457554015893473, -0.0272203446692936])


def _table_2f140(steps: int = 141):
    """(opening as a fraction of the stroke, fingertip height, how far closed as a
    fraction of the driving joint's travel) along the stroke."""
    half = np.array([0.015, 0.035, 0.00375])                   # the pad box, half sizes
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    rows = []
    for f in np.linspace(0.0, 0.7, steps):
        pad = _pad_2f140(f)
        points = (pad[:3, :3] @ corners.T).T + pad[:3, 3]
        inner = -points[:, 1].max()                            # its inner face, from the middle
        rows.append((2 * inner, points[:, 2].max()))           # opening, fingertip height
    rows = np.array(rows)
    opening = np.clip(rows[:, 0] / rows[0, 0], 0.0, 1.0)
    closed = np.linspace(0.0, 1.0, steps)                      # f / 0.7
    return opening[::-1], rows[::-1, 1], closed[::-1]           # rising opening


GRIPPERS: Dict[str, dict] = {
    # stroke: the real gripper's (m); tcp: flange to the closed fingertips with
    # Robotiq's coupling (m), the manual's table 6.2.3.
    "2f140": {"stroke": 0.140, "tcp": 0.244},
    "2f85": {"stroke": 0.085, "tcp": 0.174},
}
_OPENING, _TIP, _CLOSED = _table_2f140()


def rise(width: float, model: str = DEFAULT) -> float:
    """How much higher (m) the fingertips are, open to ``width`` (m), than closed:
    0 closed, 23.7 mm fully open (2F-140). For the 2F-85, whose linkage is not
    modelled here, 0."""
    if model != "2f140":
        return 0.0
    fraction = min(max(width / GRIPPERS[model]["stroke"], 0.0), 1.0)
    closed = float(_TIP[0])                     # the fingertips farthest out: closed
    return closed - float(np.interp(fraction, _OPENING, _TIP))


def closing_for(width: float, model: str = DEFAULT) -> float:
    """The gripper command (0 open .. 1 closed) that opens the fingers to
    ``width`` (m): open no wider than a part needs, where neighbours stand close
    (the 2F-140 opens to 14 cm). For the 2F-85, the stroke laid out evenly."""
    fraction = min(max(width / GRIPPERS[model]["stroke"], 0.0), 1.0)
    if model != "2f140":
        return 1.0 - fraction
    return float(np.interp(fraction, _OPENING, _CLOSED))


def width_at(position: float, model: str = DEFAULT) -> float:
    """The opening (m) the fingers stand at, from the gripper's position (0 open ..
    1 closed): the inverse of closing_for. On the real arm the position scale's
    ends are to be measured (fully closed on nothing read 0.79 once)."""
    if model != "2f140":
        return (1.0 - min(max(position, 0.0), 1.0)) * GRIPPERS[model]["stroke"]
    order = np.argsort(_CLOSED)
    return float(np.interp(position, np.asarray(_CLOSED)[order],
                           np.asarray(_OPENING)[order])) * GRIPPERS[model]["stroke"]


def stroke(model: str = DEFAULT) -> float:
    return GRIPPERS[model]["stroke"]
