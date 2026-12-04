"""The Gen3 through Kinova's Kortex Python API (kortex_api, from Kinova's
Artifactory; it pins protobuf to 3.20 or older, so give it its own environment:
docker/kortex.Dockerfile).

The arm plans its own moves: each motion is one "reach pose" (or "reach joint
angles") action, and the arm's controller takes it there, within its joint limits,
in a straight line in Cartesian space. Nothing avoids obstacles: set protection
zones in the Web App.

Started from the diploma thesis's takeover_kinova/kortex.py (pose conventions,
the 7-DOF rest posture), with motions that can be cancelled mid-way, gripper waits
that end when the fingers stop, and a holding range instead of one threshold.
"""

import math
import threading
import time
from typing import Optional, Sequence

import numpy as np

from gen3.arm import Arm, Cancelled
from gen3.poses import (TCP_OFFSET, YAW_OFFSET_DEG, flange_from_grip, grip_from_flange,
                        joint_degrees)

# The rest posture of the lab's 7-DOF arm: Kinova's retract posture (the Menagerie
# model's key "retract", models/kinova_gen3), rad: folded, the tool pointing down.
REST_7DOF = (0.0, -0.34906585, 3.14159265, -2.54818071, 0.0, -0.87266463, 1.57079633)


class KortexArm(Arm):

    tool_transform = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # read from the arm on connecting
    # The fingers' speed as a fraction of the gripper's full speed; None: full
    # speed (a position command alone). Set by the caller: a choice, not a measure.
    gripper_speed = None
    # Where the camera really sits against the mount gen3 assumes (CAMERA_MOUNTS),
    # in the flange's frame (m): measured on the arm by the caller; zero: as assumed.
    camera_shift = (0.0, 0.0, 0.0)

    def __init__(self, ip: str = "192.168.1.10", username: str = "admin",
                 password: str = "admin", base: Sequence[float] = (0.0, 0.0, 0.0),
                 tcp_offset: float = TCP_OFFSET, yaw_offset_deg: float = YAW_OFFSET_DEG,
                 speed: float = 0.10, turn_speed_deg: float = 30.0,
                 joint_speed_deg: float = 30.0,
                 move_timeout_s: float = 30.0, holding_range: Sequence[float] = (0.05, 0.90),
                 gripper_timeout_s: float = 5.0, rest: Sequence[float] = REST_7DOF,
                 connect_timeout_s: float = 5.0):
        """``base``: where the arm's base is in the caller's frame (e.g. a table's),
        added to every position; zero to work in the base frame. ``speed`` (m/s) and
        ``turn_speed_deg`` (deg/s) cap every Cartesian move: start slow.
        ``joint_speed_deg`` (deg/s) caps every joint move (move_joints, rest), which
        otherwise runs at the arm's own default speed.
        ``holding_range``: finger positions (0 open .. 1 closed) between which the
        fingers have stopped on something. Both ends are guesses until measured."""
        self.ip, self.username, self.password = ip, username, password
        self.base = np.asarray(base, dtype=float)
        self.tcp_offset, self.yaw_offset_deg = tcp_offset, yaw_offset_deg
        self.speed, self.turn_speed_deg = speed, turn_speed_deg
        self.joint_speed_deg = joint_speed_deg
        self.move_timeout_s = move_timeout_s
        self.holding_range = tuple(holding_range)
        self.gripper_timeout_s = gripper_timeout_s
        self.rest_posture = list(rest)
        self.connect_timeout_s = connect_timeout_s
        self._transport = self._session = None
        self.base_client = self.cyclic = None
        self.device_manager = self.vision_config = None
        self.last_error = None
        self._lock = threading.Lock()

    # ---- connection ---------------------------------------------------------
    def connect(self, read_only: bool = False) -> "KortexArm":
        """``read_only``: a second session that only reads (a viewer): it leaves the
        servoing mode alone, so it cannot disturb whoever is commanding the arm."""
        from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
        from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
        from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
        from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
        from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient
        from kortex_api.autogen.messages import Base_pb2, Session_pb2
        from kortex_api.RouterClient import RouterClient
        from kortex_api.SessionManager import SessionManager
        try:
            from kortex_api.TCPTransport import TCPTransport
        except ImportError as e:
            raise ImportError(
                "kortex_api has no TCPTransport: this is Kortex API 3.x, which is for "
                "Kinova's Link arms (MQTT and UDP, no gripper or stored-action calls). "
                "The Gen3 needs 2.x: install kortex_api 2.8.0 (docker/kortex.Dockerfile).") from e
        self._transport = TCPTransport()
        router = RouterClient(self._transport, RouterClient.basicErrorCallback)
        # Kortex connects with no timeout: an address that does not answer would
        # wait out the system's own (75 s or more). Time-limit the connect only;
        # Kortex's receive thread expects a blocking socket afterwards.
        sock = getattr(self._transport, "sock", None)
        if sock is not None:
            sock.settimeout(self.connect_timeout_s)
        try:
            self._transport.connect(self.ip, 10000)
        except OSError as e:
            self._transport = None
            raise ConnectionError(
                f"cannot reach the Gen3 at {self.ip}:10000 ({e.strerror or e!r}). Is it on, "
                "and is this machine on its network (the arm's default address is "
                "192.168.1.10)?") from e
        if sock is not None:
            sock.settimeout(None)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = self.username, self.password
        info.session_inactivity_timeout = 60000        # ms
        info.connection_inactivity_timeout = 2000      # ms
        self._session = SessionManager(router)
        self._session.CreateSession(info)
        self.base_client, self.cyclic = BaseClient(router), BaseCyclicClient(router)
        self.device_manager = DeviceManagerClient(router)
        self.vision_config = VisionConfigClient(router)
        self.control_config = ControlConfigClient(router)
        self.tool_transform = self._read_tool()
        self._cap_speeds()
        self._load_camera_shift()
        if not read_only:
            mode = Base_pb2.ServoingModeInformation()
            mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
            self.base_client.SetServoingMode(mode)
        return self

    def close(self) -> None:
        if self._session is not None:
            from kortex_api.RouterClient import RouterClientSendOptions
            options = RouterClientSendOptions()
            options.timeout_ms = 1000
            try:
                self._session.CloseSession(options)
            finally:
                self._session = None
        if self._transport is not None:
            self._transport.disconnect()
            self._transport = None

    def clear_faults(self) -> None:
        with self._lock:
            self.base_client.ClearFaults()

    # ---- the tool set on the arm ----------------------------------------------
    def _read_tool(self) -> list:
        """The tool transform set on the arm (Web App: Configurations, Tool):
        [x, y, z, theta_x, theta_y, theta_z] from the flange. With one set, the arm
        reports and takes the pose of that point, not the flange's (2026-11-30: the
        lab's arm had z = 0.2 m, and every pose gen3 read or sent was 0.2 m off along
        the tool)."""
        t = self.control_config.GetToolConfiguration().tool_transform
        return [float(t.x), float(t.y), float(t.z),
                float(t.theta_x), float(t.theta_y), float(t.theta_z)]

    def _load_camera_shift(self) -> None:
        """Where the wrist camera really sits against the mount gen3 assumes, if this
        arm's calibration file (gen3.bringup) records it: "camera_shift", [x, y, z]
        in the flange's frame (m). A shift set before connecting is kept."""
        if any(self.camera_shift):
            return
        try:
            from gen3 import bringup
            shift = bringup.load().get("camera_shift")
        except (FileNotFoundError, ValueError):
            return
        if shift:
            self.camera_shift = tuple(float(v) for v in shift)

    def _cap_speeds(self) -> None:
        """Keep the straight-line speeds within the arm's own limits (Web App:
        2026-11-30, 0.1 m/s and 20 deg/s): a move asked faster is refused, and a
        turn with almost no travel was refused without a word (the move waited out
        its time limit). The limits of its trajectory modes that set them."""
        from kortex_api.autogen.messages import ControlConfig_pb2
        modes = (ControlConfig_pb2.CARTESIAN_TRAJECTORY,
                 ControlConfig_pb2.CARTESIAN_WAYPOINT_TRAJECTORY)
        try:
            limits = [m for m in self.control_config.GetAllKinematicSoftLimits().kinematic_limits_list
                      if m.control_mode in modes]
        except Exception:
            return
        linear = [m.twist_linear for m in limits if m.twist_linear > 0]
        angular = [m.twist_angular for m in limits if m.twist_angular > 0]
        if linear:
            self.speed = min(float(self.speed), float(min(linear)))
        if angular:
            self.turn_speed_deg = min(float(self.turn_speed_deg), float(min(angular)))

    def _from_arm(self, pose) -> list:
        """A pose as the arm reports it (its tool's) -> the flange's."""
        from gen3.camera import pose_matrix
        from gen3.poses import angles
        m = pose_matrix(pose) @ np.linalg.inv(pose_matrix(self.tool_transform))
        return [*m[:3, 3].tolist(), *angles(m[:3, :3])]

    def _to_arm(self, pose) -> list:
        """A flange pose -> the pose of the arm's tool, which is what it takes."""
        from gen3.camera import pose_matrix
        from gen3.poses import angles
        m = pose_matrix(pose) @ pose_matrix(self.tool_transform)
        return [*m[:3, 3].tolist(), *angles(m[:3, :3])]

    # ---- motion -------------------------------------------------------------
    def _flange(self, pose) -> list:
        """A grip pose in the caller's frame -> the flange pose in the arm's."""
        local = [*(np.asarray(pose[:3], dtype=float) - self.base), *pose[3:6]]
        return [float(v) for v in flange_from_grip(local, self.tcp_offset)]

    # Kinova's stated repeatability for the Gen3 (m): closer than this to a target,
    # the arm is there as nearly as it can be.
    REPEATABILITY = 0.0001

    def _already_at(self, pose) -> bool:
        """The grip point already at ``pose``: the arm sends no end for a move of
        no length, and the move would wait out its time limit (2026-11-30). Its
        position within the repeatability, and its turn within the same distance at
        the grip point's reach from the flange."""
        from gen3.poses import rotation
        now = list(self.tool_pose())
        if np.linalg.norm(np.subtract(now[:3], pose[:3])) > self.REPEATABILITY:
            return False
        r = rotation(now[3:6]).T @ rotation(pose[3:6])
        angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0)))
        return angle * self.tcp_offset <= self.REPEATABILITY

    def _halfway(self, pose):
        """The pose halfway from the grip point's now to ``pose`` if the hand must
        turn more than a quarter turn to get there, else None. Near a half turn the
        arm's planner stalls: it turned 171 of 179 deg and never ended, twice
        (2026-11-30). Each half of a turn up to a half turn is at most a quarter."""
        from gen3.poses import angles, rotation
        now = list(self.tool_pose())
        r0, r1 = rotation(now[3:6]), rotation(pose[3:6])
        rel = r0.T @ r1
        angle = math.acos(max(-1.0, min(1.0, (np.trace(rel) - 1.0) / 2.0)))
        if angle <= math.pi / 2:
            return None
        # The axis of the turn (the hand's frame), and half the turn about it.
        w = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
        if np.linalg.norm(w) < 1e-9:                     # a half turn exactly: any axis
            vals, vecs = np.linalg.eigh(rel + rel.T)    # the one it keeps
            w = vecs[:, int(np.argmax(vals))]
        axis = w / np.linalg.norm(w)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        half = np.eye(3) + math.sin(angle / 2) * k + (1 - math.cos(angle / 2)) * (k @ k)
        middle = (np.asarray(now[:3]) + np.asarray(pose[:3], dtype=float)) / 2
        return [*middle.tolist(), *angles(r0 @ half)]

    def reach(self, pose, cancel=None) -> bool:
        from kortex_api.autogen.messages import Base_pb2
        if self._already_at(pose):
            return True
        halfway = self._halfway(pose)
        if halfway is not None and not self.reach(halfway, cancel):
            return False
        action = Base_pb2.Action()
        action.name = "reach"
        _set_pose(action.reach_pose.target_pose, self._to_arm(self._flange(pose)))
        speed = action.reach_pose.constraint.speed
        speed.translation, speed.orientation = float(self.speed), float(self.turn_speed_deg)
        return self._execute(lambda: self.base_client.ExecuteAction(action), cancel)

    def follow(self, poses, blend: float = 0.0, cancel=None) -> bool:
        """The grip point through each pose in turn, as one trajectory (Kinova's
        110-Waypoints): straight lines at ``speed``, ``turn_speed_deg``. ``blend`` (m):
        at each pose but the first and last, round the corner off within this
        distance instead of stopping there. The arm checks the whole trajectory
        before it starts: False, with its findings in ``last_error``, if any of it is
        out of reach or invalid, and the arm does not move."""
        from kortex_api.autogen.messages import Base_pb2
        from kortex_api.Exceptions.KException import KException
        poses = list(poses)
        if not poses:
            return True
        trajectory = Base_pb2.WaypointList()
        trajectory.duration, trajectory.use_optimal_blending = 0.0, False
        for k, pose in enumerate(poses):
            waypoint = trajectory.waypoints.add()
            waypoint.name = f"waypoint_{k}"
            cartesian = waypoint.cartesian_waypoint
            _set_pose(cartesian.pose, self._to_arm(self._flange(pose)))
            cartesian.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
            cartesian.maximum_linear_velocity = float(self.speed)
            cartesian.maximum_angular_velocity = float(self.turn_speed_deg)
            # the first and last must stop (INITIAL/FINAL_WAYPOINT_NO_STOP otherwise)
            cartesian.blending_radius = float(blend) if 0 < k < len(poses) - 1 else 0.0
        self.last_error = None
        try:
            with self._lock:
                report = self.base_client.ValidateWaypointList(trajectory)
        except KException as e:
            self.last_error = f"refused: {e}".strip()
            return False
        errors = report.trajectory_error_report.trajectory_error_elements
        if len(errors):
            self.last_error = "invalid trajectory: " + "; ".join(
                f"waypoint {e.waypoint_index}: {_name(Base_pb2.TrajectoryErrorType, e.error_type)}"
                + (f" ({e.message})" if e.message else "") for e in errors)
            return False
        return self._execute(lambda: self.base_client.ExecuteWaypointTrajectory(trajectory),
                             cancel, timeout_s=self.move_timeout_s * len(poses))

    def move_joints(self, degrees, cancel=None) -> bool:
        from kortex_api.autogen.messages import Base_pb2
        # One angle per actuator: a command with fewer (a 6-joint posture sent to
        # a 7-joint arm) would move only the first joints, whatever the rest do.
        have = len(self.joint_positions())
        if len(degrees) != have:
            self.last_error = (f"refused: {len(degrees)} joint angles for an arm with "
                               f"{have} actuators")
            return False
        action = Base_pb2.Action()
        action.name = "joints"
        for k, value in enumerate(degrees):
            joint = action.reach_joint_angles.joint_angles.joint_angles.add()
            # As the arm reports them, 0..360: its inverse kinematics can answer
            # 363 or -52, which it then refuses as a target (METHOD_FAILED).
            joint.joint_identifier, joint.value = k, float(value) % 360.0
        # Without a constraint the arm moves its joints at its own default speed. A
        # speed constraint is refused (METHOD_FAILED, real arm 2026-11-30: Kortex
        # lists JOINT_CONSTRAINT_SPEED as not implemented): a duration instead, the
        # largest joint turn at joint_speed_deg. Joints 1, 3, 5, 7 turn without end
        # (the short way round); 2, 4, 6 have stops (the way between the angles).
        now = [float(v) for v in self.joint_positions()]
        turns = []
        for k, (q0, q1) in enumerate(zip(now, degrees)):
            d = (float(q1) - q0 + 180.0) % 360.0 - 180.0
            if k % 2 == 1:
                d = ((float(q1) + 180.0) % 360.0) - ((q0 + 180.0) % 360.0)
            turns.append(abs(d))
        if max(turns) == 0.0:                         # already there
            return True
        if not self._back_inside(degrees, cancel):
            return False
        duration = self._joint_move_time(degrees, max(turns) / float(self.joint_speed_deg))
        if duration is None:
            return False
        if duration == 0.0:                           # the arm says it is already there
            return True
        action.reach_joint_angles.constraint.type = Base_pb2.JOINT_CONSTRAINT_DURATION
        action.reach_joint_angles.constraint.value = duration
        return self._execute(lambda: self.base_client.ExecuteAction(action), cancel)

    def _back_inside(self, degrees, cancel=None) -> bool:
        """A joint already past its position limit (Kinova's retract posture leaves
        joint 4 at -152.5 deg, its limit 147.8: 2026-12-01) makes the arm refuse
        every move it checks, whatever the target. Such a joint is turned back to
        its limit first, alone, by the arm's own reach move, timed by the arm; the
        limits are the arm's, from its refusal. True if nothing was past a limit, or it is back now."""
        import re
        from kortex_api.autogen.messages import Base_pb2
        wl = Base_pb2.WaypointList()
        wl.use_optimal_blending = False
        wp = wl.waypoints.add()
        wp.name = "check"
        wp.angular_waypoint.angles.extend([float(v) % 360.0 for v in degrees])
        # Slow, so only the positions matter: the longest the arm takes (its refusal
        # of more: "Duration exceeds maximum limit of 100.000000 seconds", 2026-12-01).
        wp.angular_waypoint.duration = 100.0
        with self._lock:
            report = self.base_client.ValidateWaypointList(wl)
        now = [float(v) for v in self.joint_positions()]
        back = list(now)
        for e in report.trajectory_error_report.trajectory_error_elements:
            if e.error_type != Base_pb2.TRAJECTORY_ERROR_TYPE_INVALID_JOINT_POSITION:
                continue
            m = re.search(r"Actuator \((\d+)\)", e.message)
            if m is None:
                continue
            k = int(m.group(1))
            signed = (now[k] + 180.0) % 360.0 - 180.0
            if e.min_value <= signed <= e.max_value:
                continue                                      # the target is out, not the arm
            back[k] = float(e.min_value if signed < e.min_value else e.max_value)
        if back == now:
            return True
        print("past a joint limit: turning back to it first (%s)" % ", ".join(
            "joint %d %.1f -> %.1f deg" % (k + 1, (n + 180.0) % 360.0 - 180.0, b)
            for k, (n, b) in enumerate(zip(now, back)) if b != n))
        action = Base_pb2.Action()
        action.name = "back inside the joint limits"
        for k, value in enumerate(back):
            joint = action.reach_joint_angles.joint_angles.joint_angles.add()
            joint.joint_identifier, joint.value = k, float(value) % 360.0
        # No time given: the arm times it itself, as its stored moves do (Home,
        # Retract: no constraint); given one (0.72 s from its limits), it refused
        # the move (METHOD_FAILED, 2026-12-01).
        if not self._execute(lambda: self.base_client.ExecuteAction(action), cancel):
            self.last_error = "could not turn back inside the joint limits: " + self.last_error
            return False
        return True

    def _joint_move_time(self, degrees, duration: float):
        """The move's time, made long enough for the arm's own joint speed limits
        (Web App: 25 deg/s on the lab's arm, 2026-11-30) and acceleration limits.
        The arm checks a move without making it. Where a joint would go too fast,
        the time is first stretched by how far over it goes (speeds scale with
        1/time, accelerations with 1/time squared); if that lands just short, the time is doubled until the arm
        accepts it, then halved back towards the shortest it accepts. None, with
        last_error, if the arm refuses the move for any other reason."""
        from kortex_api.autogen.messages import Base_pb2

        def check(d):
            wl = Base_pb2.WaypointList()
            wl.use_optimal_blending = False
            wp = wl.waypoints.add()
            wp.name = "check"
            wp.angular_waypoint.angles.extend([float(v) % 360.0 for v in degrees])
            wp.angular_waypoint.duration = float(d)
            try:
                with self._lock:
                    report = self.base_client.ValidateWaypointList(wl)
            except Exception as e:
                # The arm counts a move too short for its clock as no time at all
                # (2026-11-30: 0.004 deg off, from rounding the saved angles): there.
                if "Duration must be greater than zero" in str(e):
                    return 0.0, []
                raise
            errors = list(report.trajectory_error_report.trajectory_error_elements)
            # Too fast or too hard a start: a longer time cures both (speeds go
            # with 1/time, accelerations with 1/time squared).
            still = (Base_pb2.TRAJECTORY_ERROR_TYPE_ZERO_DISTANCE,
                     Base_pb2.TRAJECTORY_ERROR_TYPE_JOINT_NO_MOTION)
            if errors and all(e.error_type in still for e in errors):
                return 0.0, []
            speed = Base_pb2.TRAJECTORY_ERROR_TYPE_INVALID_JOINT_SPEED
            accel = Base_pb2.TRAJECTORY_ERROR_TYPE_INVALID_JOINT_ACCELERATION
            ratios = [e.error_value / e.max_value if e.error_type == speed
                      else (e.error_value / e.max_value) ** 0.5
                      for e in errors if e.error_type in (speed, accel)]
            other = [e.message for e in errors if e.error_type not in (speed, accel)]
            return (max(ratios, default=None), other)

        over, other = check(duration)
        if other:
            self.last_error = "refused: " + "; ".join(other)
            return None
        if over is None:
            return float(duration)
        if over == 0.0:
            return 0.0
        low, high = duration, duration * over
        while True:                                   # a time the arm accepts
            over, other = check(high)
            if other:
                self.last_error = "refused: " + "; ".join(other)
                return None
            if over is None:
                break
            low, high = high, 2 * high
        for _ in range(4):                            # back towards the shortest
            mid = (low + high) / 2
            over, other = check(mid)
            if over is None and not other:
                high = mid
            else:
                low = mid
        return float(high)

    def rest(self, cancel=None) -> bool:
        """The rest posture (folded, out of the way). If the posture has not the
        arm's number of joints (another arm's posture), the arm's own
        stored Home instead."""
        if len(self.rest_posture) != len(self.joint_positions()):
            return self.home(cancel)
        return self.move_joints(joint_degrees(self.rest_posture), cancel)

    def home(self, cancel=None) -> bool:
        from kortex_api.autogen.messages import Base_pb2
        kind = Base_pb2.RequestedActionType()
        kind.action_type = Base_pb2.REACH_JOINT_ANGLES
        with self._lock:
            actions = self.base_client.ReadAllActions(kind).action_list
        handle = next((a.handle for a in actions if a.name == "Home"), None)
        if handle is None:
            raise RuntimeError("the arm has no stored action named Home")
        return self._execute(lambda: self.base_client.ExecuteActionFromReference(handle), cancel)

    def stop(self) -> None:
        if self.base_client is not None:
            with self._lock:
                self.base_client.Stop()

    def _execute(self, start, cancel, timeout_s: Optional[float] = None) -> bool:
        """Start an action and wait for its end: True if it ended, False if the arm
        refused it (KServerException), aborted it or it took too long, with the
        reason in ``last_error``. Cancelled if ``cancel`` was set meanwhile."""
        from kortex_api.autogen.messages import Base_pb2
        from kortex_api.Exceptions.KException import KException
        ended, how = threading.Event(), []
        self.last_error = None

        def on_event(notification):
            if notification.action_event in (Base_pb2.ACTION_END, Base_pb2.ACTION_ABORT):
                how.append(notification)
                ended.set()

        with self._lock:
            handle = self.base_client.OnNotificationActionTopic(on_event,
                                                                Base_pb2.NotificationOptions())
        try:
            try:
                with self._lock:
                    start()
            except KException as e:
                self.last_error = f"refused: {e}".strip()
                return False
            timeout_s = self.move_timeout_s if timeout_s is None else timeout_s
            deadline = time.monotonic() + timeout_s
            try:
                while not ended.wait(0.02):
                    if cancel is not None and cancel.is_set():
                        self.stop()
                        raise Cancelled()
                    if time.monotonic() > deadline:
                        self.stop()
                        self.last_error = f"timed out after {timeout_s} s"
                        return False
            except KeyboardInterrupt:
                # Ctrl+C mid-move: the arm stops too, not only this program (it
                # would finish the move on its own).
                self.stop()
                raise
        finally:
            with self._lock:
                self.base_client.Unsubscribe(handle)
        if how[0].action_event == Base_pb2.ACTION_END:
            return True
        self.last_error = "aborted: " + _sub_error(how[0].abort_details)
        return False

    # ---- velocity -------------------------------------------------------------
    def send_twist(self, linear, angular=(0.0, 0.0, 0.0), frame: str = "base") -> bool:
        """Move at a velocity until stop() or the next twist (Kinova's 102/03):
        ``linear`` (m/s) and ``angular`` (deg/s) along the axes of the base frame,
        or of the tool frame with frame="tool". Scaled down (direction kept) to
        ``speed`` and ``turn_speed_deg``. Returns at once: True if the arm took it.
        Rotations turn about the arm's tool point, the flange unless the gripper is
        set as the tool in the Web App, not about the grip point."""
        from kortex_api.autogen.messages import Base_pb2
        from kortex_api.Exceptions.KException import KException
        frames = {"base": Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE,
                  "tool": Base_pb2.CARTESIAN_REFERENCE_FRAME_TOOL}
        if frame not in frames:
            raise ValueError(f"frame must be 'base' or 'tool', not {frame!r}")
        command = Base_pb2.TwistCommand()
        command.reference_frame = frames[frame]
        twist = command.twist
        twist.linear_x, twist.linear_y, twist.linear_z = _capped(linear, self.speed)
        twist.angular_x, twist.angular_y, twist.angular_z = _capped(angular, self.turn_speed_deg)
        self.last_error = None
        try:
            with self._lock:
                self.base_client.SendTwistCommand(command)
        except KException as e:
            self.last_error = f"refused: {e}".strip()
            return False
        return True

    def move_until_contact(self, direction, force: float = 8.0, max_distance: float = 0.10,
                           speed: float = 0.02, cancel=None) -> bool:
        """The grip point in a straight line along ``direction`` (caller's frame, any
        length) at ``speed`` m/s (at most ``speed`` of the arm) until the external
        force on the tool the arm estimates has changed by ``force`` N since the
        start: True, arm stopped. False if it went ``max_distance`` m with no
        contact, or the arm refused (``last_error``). The estimate comes from the
        joint torques: it is noisy (a few N) and lags, so calibrate ``force`` on the
        arm and keep ``speed`` low; the arm presses a little past the threshold."""
        d = np.asarray(direction, dtype=float)
        if np.linalg.norm(d) == 0:
            raise ValueError("direction is zero")
        v = min(float(speed), float(self.speed))
        start = self._feedback()
        start_point, start_force = _point(start), _force(start)
        if not self.send_twist(d / np.linalg.norm(d) * v):
            return False
        deadline = time.monotonic() + 2 * max_distance / v + 2.0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                f = self._feedback()
                if np.linalg.norm(_force(f) - start_force) >= force:
                    return True
                if np.linalg.norm(_point(f) - start_point) >= max_distance:
                    self.last_error = f"no contact within {max_distance} m"
                    return False
                if time.monotonic() > deadline:
                    self.last_error = "no contact before the time limit"
                    return False
                time.sleep(0.01)
        finally:
            self.stop()

    # ---- reachability ---------------------------------------------------------
    def joints_for(self, pose) -> Optional[list]:
        """Joint angles (deg) that put the grip point at ``pose``, from the arm's own
        inverse kinematics (Kinova's 111), starting from the joints' present angles;
        None if it finds none (why: ``last_error``). The end pose only: not the
        straight-line way there, protection zones or collisions."""
        from kortex_api.autogen.messages import Base_pb2
        from kortex_api.Exceptions.KException import KException
        data = Base_pb2.IKData()
        _set_pose(data.cartesian_pose, self._to_arm(self._flange(pose)))
        for angle in self.joint_positions():
            data.guess.joint_angles.add().value = float(angle)
        try:
            with self._lock:
                solution = self.base_client.ComputeInverseKinematics(data)
        except KException as e:
            self.last_error = f"no inverse kinematics solution: {e}".strip()
            return None
        return [float(j.value) for j in solution.joint_angles]

    def reachable(self, pose) -> bool:
        return self.joints_for(pose) is not None

    # ---- vision module ----------------------------------------------------------
    def _vision_device(self) -> int:
        from kortex_api.autogen.messages import DeviceConfig_pb2
        with self._lock:
            devices = self.device_manager.ReadAllDevices().device_handle
        vision = [d.device_identifier for d in devices if d.device_type == DeviceConfig_pb2.VISION]
        if not vision:
            raise RuntimeError("the arm reports no vision module")
        return vision[0]

    def camera_extrinsics(self) -> dict:
        """The vision module's stored calibration between its depth and colour
        sensors (Kinova's 500/02): {"rotation": 3x3, "translation": [x, y, z] (m)},
        as the arm gives it. Which way it maps (depth to colour, by Kinova's
        examples) is to be checked on the arm against CAMERA_MOUNTS."""
        device = self._vision_device()
        with self._lock:
            e = self.vision_config.GetExtrinsicParameters(device)
        r = e.rotation
        return {"rotation": [[float(r.row1.column1), float(r.row1.column2), float(r.row1.column3)],
                             [float(r.row2.column1), float(r.row2.column2), float(r.row2.column3)],
                             [float(r.row3.column1), float(r.row3.column2), float(r.row3.column3)]],
                "translation": [float(e.translation.t_x), float(e.translation.t_y),
                                float(e.translation.t_z)]}

    def camera_pose(self, sensor: str = "color") -> np.ndarray:
        """Where a camera is now: the 4x4 of its optical frame (z along the view,
        x right, y down in the picture) in the caller's frame, from the flange's
        pose and the mount (gen3.camera.CAMERA_MOUNTS). Points from
        gen3.camera.deproject() go into the base frame with to_frame(points, this)."""
        from gen3.camera import mount_matrix, pose_matrix
        f = self._feedback()
        flange = pose_matrix(self._from_arm([f.tool_pose_x, f.tool_pose_y, f.tool_pose_z,
                                             f.tool_pose_theta_x, f.tool_pose_theta_y,
                                             f.tool_pose_theta_z]))
        flange[:3, 3] += self.base
        pose = flange @ mount_matrix(sensor)
        pose[:3, 3] += flange[:3, :3] @ np.asarray(self.camera_shift, dtype=float)
        return pose

    def color_stream(self, tcp: bool = True):
        from gen3.camera import ColorStream
        return ColorStream(self.ip, tcp=tcp)

    def depth_stream(self, tcp: bool = True):
        """At the depth camera's present resolution, as the arm reports it."""
        from gen3.camera import DepthStream
        try:
            k = self.camera_intrinsics("depth")
            size = (k["width"], k["height"]) if k["width"] else (480, 270)
        except Exception:
            size = (480, 270)
        return DepthStream(self.ip, *size, tcp=tcp)

    def camera_intrinsics(self, sensor: str = "color") -> dict:
        """The vision module's calibration at its present resolution, as the arm
        stores it (Kinova's 500/01): {"width", "height", "fx", "fy", "cx", "cy"
        (pixels), "distortion": [k1, k2, p1, p2, k3] (OpenCV's order)}. ``sensor``:
        "color" or "depth". gen3.camera.camera_matrix() turns it into OpenCV's."""
        from kortex_api.autogen.messages import VisionConfig_pb2
        sensors = {"color": VisionConfig_pb2.SENSOR_COLOR, "depth": VisionConfig_pb2.SENSOR_DEPTH}
        if sensor not in sensors:
            raise ValueError(f"sensor must be 'color' or 'depth', not {sensor!r}")
        device = self._vision_device()
        which = VisionConfig_pb2.SensorIdentifier()
        which.sensor = sensors[sensor]
        with self._lock:
            p = self.vision_config.GetIntrinsicParameters(which, device)
        size = VisionConfig_pb2.Resolution.Name(p.resolution).split("_")[-1]   # e.g. 1280x720
        width, height = (int(n) for n in size.split("x")) if "x" in size else (None, None)
        c = p.distortion_coeffs
        return {"width": width, "height": height,
                "fx": float(p.focal_length_x), "fy": float(p.focal_length_y),
                "cx": float(p.principal_point_x), "cy": float(p.principal_point_y),
                "distortion": [float(c.k1), float(c.k2), float(c.p1), float(c.p2), float(c.k3)]}

    # ---- gripper ------------------------------------------------------------
    def set_gripper(self, position: float, cancel=None) -> bool:
        if self.gripper_speed:
            self._gripper_slowly(float(position), float(self.gripper_speed), cancel)
        return self._gripper_to(position, cancel)

    def _gripper_slowly(self, target: float, speed: float, cancel=None) -> None:
        """Fingers towards ``target`` at ``speed`` (a speed command), stopping once
        they reach it or stop moving (closed on something). The position command
        that follows then finishes the move and holds with the gripper's force.
        Kortex's speed commands: which sign opens is checked on the fingers'
        own readings (it flips if they move the wrong way)."""
        from kortex_api.autogen.messages import Base_pb2
        from kortex_api.Exceptions.KException import KException
        now = self.gripper_position()
        if now is None or abs(target - now) < 0.002:   # 0.002: as still, below
            return
        sign = 1.0 if target > now else -1.0            # readings: 0 open, 1 closed
        towards = -sign                                 # Kortex: a positive speed opens
        flipped = False

        def send(value):
            command = Base_pb2.GripperCommand()
            command.mode = Base_pb2.GRIPPER_SPEED
            finger = command.gripper.finger.add()
            finger.finger_identifier, finger.value = 1, float(value)
            with self._lock:
                self.base_client.SendGripperCommand(command)
        try:
            send(towards * speed)
            start, last, still, first = time.monotonic(), now, 0, now
            while time.monotonic() - start < self.gripper_timeout_s / speed:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                time.sleep(0.05)
                pos = self.gripper_position()
                if pos is None:
                    continue
                if (target - pos) * sign <= 0:          # there
                    break
                if not flipped and (pos - first) * sign < -0.01:   # the wrong way
                    towards, flipped, first = -towards, True, pos
                    send(towards * speed)
                    continue
                still = still + 1 if abs(pos - last) < 0.002 else 0
                last = pos
                if still >= 5 and time.monotonic() - start > 0.3:
                    break                               # stopped on something
        except KException:
            pass                                        # the position command still runs
        finally:                                        # also on Ctrl+C: the fingers stop
            try:
                send(0.0)
            except KException:
                pass

    def _gripper_to(self, position: float, cancel=None) -> bool:
        from kortex_api.autogen.messages import Base_pb2
        command = Base_pb2.GripperCommand()
        command.mode = Base_pb2.GRIPPER_POSITION
        finger = command.gripper.finger.add()
        finger.finger_identifier, finger.value = 1, float(position)
        from kortex_api.Exceptions.KException import KException
        self.last_error = None
        try:
            with self._lock:
                self.base_client.SendGripperCommand(command)
        except KException as e:
            self.last_error = f"refused: {e}".strip()
            return False
        start, last, still = time.monotonic(), None, 0
        while time.monotonic() - start < self.gripper_timeout_s:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            time.sleep(0.05)
            now = self.gripper_position()
            if now is None:
                continue
            still = still + 1 if last is not None and abs(now - last) < 0.002 else 0
            last = now
            if still >= 5 and time.monotonic() - start > 0.3:
                return True
        self.last_error = f"the fingers still moved after {self.gripper_timeout_s} s"
        return False

    def gripper_position(self) -> Optional[float]:
        from kortex_api.autogen.messages import Base_pb2
        request = Base_pb2.GripperRequest()
        request.mode = Base_pb2.GRIPPER_POSITION
        with self._lock:
            measure = self.base_client.GetMeasuredGripperMovement(request)
        return float(measure.finger[0].value) if len(measure.finger) else None

    def holding(self) -> bool:
        position = self.gripper_position()
        low, high = self.holding_range
        return position is not None and low < position < high

    # ---- state ----------------------------------------------------------------
    def status(self) -> dict:
        from kortex_api.autogen.messages import Base_pb2, Common_pb2
        with self._lock:
            state = self.base_client.GetArmState().active_state
            mode = self.base_client.GetServoingMode().servoing_mode
        try:
            with self._lock:
                firmware = self.base_client.GetFirmwareBundleVersions().main_bundle_version
        except Exception:
            firmware = None
        try:
            with self._lock:
                zones = self.base_client.ReadAllProtectionZones().protection_zones
            zones = [{"name": z.name, "enabled": bool(z.is_enabled),
                      "shape": _name(Base_pb2.ShapeType, z.shape.shape_type),
                      "origin": [float(z.shape.origin.x), float(z.shape.origin.y),
                                 float(z.shape.origin.z)],
                      "dimensions": [float(v) for v in z.shape.dimensions]} for z in zones]
        except Exception:
            zones = None
        try:
            from importlib.metadata import version
            api = version("kortex_api")
        except Exception:
            api = None
        return {"arm_state": Common_pb2.ArmState.Name(state),
                "servoing": Base_pb2.ServoingMode.Name(mode),
                "firmware": firmware or None, "api": api, "protection_zones": zones,
                "tool_pose": self.tool_pose(), "gripper": self.gripper_position()}

    def _feedback(self):
        with self._lock:
            return self.cyclic.RefreshFeedback().base

    def joint_positions(self) -> list:
        """Each actuator's position, degrees (0..360, as the arm reports them)."""
        with self._lock:
            actuators = self.cyclic.RefreshFeedback().actuators
        return [float(a.position) for a in actuators]

    def _grip(self, f) -> list:
        grip = grip_from_flange(self._from_arm([f.tool_pose_x, f.tool_pose_y, f.tool_pose_z,
                                                f.tool_pose_theta_x, f.tool_pose_theta_y,
                                                f.tool_pose_theta_z]), self.tcp_offset)
        return [*(np.asarray(grip[:3]) + self.base).tolist(), *grip[3:]]

    def tool_pose(self) -> list:
        return self._grip(self._feedback())

    def tool_force(self) -> np.ndarray:
        """As the arm reports it (tool_external_wrench_force_*). Which frame it is
        in is still to be checked on the arm."""
        return _force(self._feedback())


def _set_pose(target, pose) -> None:
    """Fill a Kortex Pose message from [x, y, z, theta_x, theta_y, theta_z]."""
    (target.x, target.y, target.z,
     target.theta_x, target.theta_y, target.theta_z) = (float(v) for v in pose)


def _capped(vector, limit) -> list:
    """``vector`` scaled down to length ``limit`` if longer; direction kept."""
    v = np.asarray(vector, dtype=float)
    n = np.linalg.norm(v)
    return [float(x) for x in (v * (limit / n) if n > limit else v)]


def _force(f) -> np.ndarray:
    return np.array([f.tool_external_wrench_force_x, f.tool_external_wrench_force_y,
                     f.tool_external_wrench_force_z], dtype=float)


def _point(f) -> np.ndarray:
    """The flange position: a contact move goes in a straight line at fixed
    orientation, so it moves as far as the grip point."""
    return np.array([f.tool_pose_x, f.tool_pose_y, f.tool_pose_z], dtype=float)


def _name(enum, value) -> str:
    try:
        return enum.Name(value)
    except Exception:
        return str(value)


def _sub_error(code) -> str:
    """A Kortex SubErrorCodes value by name (e.g. CONTROL_JOINT_POSITION_LIMIT)."""
    from kortex_api.autogen.messages import Base_pb2
    try:
        return Base_pb2.SubErrorCodes.Name(code)
    except Exception:
        return f"sub-error {code}"
