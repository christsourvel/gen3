"""The arm interface every backend offers, so callers do not depend on one.

All poses are of the grip point (see poses.py), in the arm's base frame unless a
backend is given a ``base`` offset. Motions block until done and return True if
the arm got there, False if it refused, aborted or timed out. Each takes an
optional ``cancel`` (threading.Event): when it is set the arm is stopped and the
call raises Cancelled. Run a motion in a thread to keep a control loop (a
behavior tree's ticks) going meanwhile, and set its event to preempt it.

    with make_arm("kortex", ip="192.168.1.10") as arm:
        arm.move_to([0.45, 0.0, 0.10], yaw=0.0)      # fingers down
        arm.set_gripper(1.0)
        print(arm.holding())
"""

import threading
import time
from typing import Optional, Sequence

import numpy as np

from gen3.poses import YAW_OFFSET_DEG, fingers_down


class Cancelled(Exception):
    """A motion was stopped because its cancel event was set."""


class Arm:
    """Interface. Backends: gen3.kortex.KortexArm (Kortex Python API), gen3.sim.SimArm
    (MuJoCo), gen3.ros.RosArm (ros2_kortex + MoveIt 2: MIGRATION TODO, ros/README.md)."""

    #: Why the last motion, gripper command or reachability check came back False
    #: or None (refused, aborted with the arm's reason, timed out, out of reach).
    last_error: Optional[str] = None
    #: The fingers-down angle convention (poses.fingers_down); calibrate per arm.
    yaw_offset_deg: float = YAW_OFFSET_DEG

    # ---- connection ---------------------------------------------------------
    def connect(self) -> "Arm":
        return self

    def close(self) -> None:
        pass

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        try:
            self.stop()
        finally:
            self.close()

    # ---- motion -------------------------------------------------------------
    def reach(self, pose: Sequence[float], cancel: Optional[threading.Event] = None) -> bool:
        """The grip point to [x, y, z, theta_x, theta_y, theta_z] (m, deg)."""
        raise NotImplementedError

    def grip_pose(self, point: Sequence[float], yaw: float) -> list:
        """The pose with the grip point at ``point``, fingers down, closing across
        ``yaw`` (rad): what move_to goes to, for reachable() and follow()."""
        return [*point, *fingers_down(yaw, self.yaw_offset_deg)]

    def move_to(self, point: Sequence[float], yaw: float,
                cancel: Optional[threading.Event] = None) -> bool:
        """The grip point to ``point``, fingers down, closing across ``yaw`` (rad)."""
        return self.reach(self.grip_pose(point, yaw), cancel)

    def follow(self, poses: Sequence[Sequence[float]], blend: float = 0.0,
               cancel: Optional[threading.Event] = None) -> bool:
        """The grip point through each pose in turn as one motion; ``blend`` (m)
        rounds off the corners at the poses in between instead of stopping. The
        whole path is checked first: False, unmoved, if any of it is out of reach."""
        raise NotImplementedError

    def move_until_contact(self, direction: Sequence[float], force: float = 8.0,
                           max_distance: float = 0.10, speed: float = 0.02,
                           cancel: Optional[threading.Event] = None) -> bool:
        """The grip point along ``direction`` (straight line, slowly) until the tool
        meets something (the estimated force changes by ``force`` N): True, stopped
        there. False if nothing within ``max_distance`` m."""
        raise NotImplementedError

    def send_twist(self, linear: Sequence[float], angular: Sequence[float] = (0.0, 0.0, 0.0),
                   frame: str = "base") -> bool:
        """Move at a velocity (m/s, deg/s; base or tool axes) until stop() or the
        next twist. Returns at once. For teleoperation and servoing."""
        raise NotImplementedError

    def move_joints(self, degrees: Sequence[float],
                    cancel: Optional[threading.Event] = None) -> bool:
        raise NotImplementedError

    def home(self, cancel: Optional[threading.Event] = None) -> bool:
        """The arm's stored Home position."""
        raise NotImplementedError

    def stop(self) -> None:
        """Stop moving now."""
        raise NotImplementedError

    # ---- reachability -----------------------------------------------------------
    def joints_for(self, pose: Sequence[float]) -> Optional[list]:
        """Joint angles (deg) that put the grip point at ``pose``, or None if there
        are none. No motion. The end pose only, not the way there."""
        raise NotImplementedError

    def reachable(self, pose: Sequence[float]) -> bool:
        """The arm can put the grip point at ``pose`` (inverse kinematics; no motion)."""
        return self.joints_for(pose) is not None

    # ---- gripper ------------------------------------------------------------
    def set_gripper(self, position: float, cancel: Optional[threading.Event] = None) -> bool:
        """Command 0 (open) .. 1 (closed) and wait until the fingers stop: on an
        object they stop short of the command."""
        raise NotImplementedError

    def gripper_position(self) -> Optional[float]:
        """Measured, 0 (open) .. 1 (closed); None if the arm does not say."""
        raise NotImplementedError

    def holding(self) -> bool:
        """Something between the fingers: they stopped inside the holding range
        (not open, not closed all the way). Calibrate the range per gripper."""
        raise NotImplementedError

    # ---- state ----------------------------------------------------------------
    def status(self) -> dict:
        """Read-only state for a pre-flight check, no motion: {"arm_state": e.g.
        "ARMSTATE_SERVOING_READY" or "ARMSTATE_IN_FAULT", "servoing": the servoing mode,
        "firmware": the arm's firmware version or None, "api": the client library's
        version or None, "protection_zones": [{"name", "enabled", "shape", "origin",
        "dimensions"}] in the arm's base frame (None if unreadable), "tool_pose":
        tool_pose(), "gripper": gripper_position()}."""
        raise NotImplementedError

    def ready(self) -> bool:
        """The arm takes commands: powered, initialised, not in fault."""
        return self.status()["arm_state"] == "ARMSTATE_SERVOING_READY"

    def clear_faults(self) -> None:
        raise NotImplementedError

    def tool_pose(self) -> list:
        """Where the grip point is: [x, y, z, theta_x, theta_y, theta_z]."""
        raise NotImplementedError

    def joint_positions(self) -> list:
        """Joint angles in degrees, base to wrist."""
        raise NotImplementedError

    def tool_point(self) -> np.ndarray:
        return np.asarray(self.tool_pose()[:3])

    def tool_force(self) -> np.ndarray:
        """The external force on the tool the arm estimates (N, base frame)."""
        raise NotImplementedError

    # ---- vision module ------------------------------------------------------------
    def camera_intrinsics(self, sensor: str = "color") -> dict:
        """The wrist camera's calibration at its present resolution: {"width",
        "height", "fx", "fy", "cx", "cy", "distortion": [k1, k2, p1, p2, k3]}."""
        raise NotImplementedError

    def color_stream(self):
        """The wrist camera's colour stream, read in a thread: latest() -> (RGB
        frame or None, when), wait_newer(t), error, close(); a context manager."""
        raise NotImplementedError

    def depth_stream(self):
        """The same for depth: uint16 millimetres, 0 where there is none."""
        raise NotImplementedError

    def camera_pose(self, sensor: str = "color") -> np.ndarray:
        """The 4x4 of a wrist camera's optical frame (z along the view, x right,
        y down in the picture) in the caller's frame, now."""
        raise NotImplementedError


def wait(seconds: float, cancel: Optional[threading.Event] = None) -> None:
    """Sleep, raising Cancelled as soon as ``cancel`` is set."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        time.sleep(min(0.02, max(0.0, end - time.monotonic())))
