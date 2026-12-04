"""A stand-in for kortex_api, so code using KortexArm can be tested with no arm
and no kortex_api installed.

    from gen3.testing import standin
    with standin() as fake:
        fake.object_at = 0.6               # closing the fingers stops on something
        arm = KortexArm().connect()
        assert arm.set_gripper(1.0) and arm.holding()

``fake`` is the pretend arm. What it does:
    motions        end ``move_s`` after they start (ACTION_END), unless
                   ``abort_next`` (ACTION_ABORT, with ``abort_reason``) or
                   ``hang`` (never ends); the reported pose becomes the target's
    refusals       ``refuse_next``: the next action, trajectory, twist or gripper
                   command raises KServerException, as the arm does in fault
    reach          inverse kinematics and trajectory checks fail for flange
                   positions farther than ``reach`` m from the base
    trajectories   validated (OUTSIDE_WORKSPACE past ``reach``), then run as a
                   motion that ends at the last waypoint
    twists         move the flange at the commanded linear velocity (base axes)
                   until Stop(); below ``contact_z`` (flange height) it stops and
                   the tool force becomes ``contact_force`` N upward
    zones          ``zones``: the protection zones ReadAllProtectionZones reports
    vision         ``vision``: a vision module with ``intrinsics`` and
                   ``extrinsics`` (False: no vision module)
    Stop()         aborts a motion in progress; counted in ``stops``
    gripper        moves toward the command 0.1 per reading; closing stops at
                   ``object_at`` if set (something between the fingers);
                   ``drop()`` lets go of it
    actions        every action sent, in ``actions``; gripper commands in ``grips``

Only the messages and calls gen3 uses are modelled.
"""

import contextlib
import sys
import threading
import types

ACTION_START, ACTION_END, ACTION_ABORT = 0, 1, 2
GRIPPER_SPEED, GRIPPER_POSITION = 2, 3
REACH_JOINT_ANGLES = 7
# The real enums' values (kortex_api 2.8.0, checked by tests/test_kortex_real_messages.py)
ARM_STATES = {"ARMSTATE_UNSPECIFIED": 0, "ARMSTATE_BASE_INITIALIZATION": 1, "ARMSTATE_IDLE": 2,
              "ARMSTATE_INITIALIZATION": 3, "ARMSTATE_IN_FAULT": 4, "ARMSTATE_MAINTENANCE": 5,
              "ARMSTATE_SERVOING_LOW_LEVEL": 6, "ARMSTATE_SERVOING_READY": 7,
              "ARMSTATE_SERVOING_PLAYING_SEQUENCE": 8,
              "ARMSTATE_SERVOING_MANUALLY_CONTROLLED": 9, "ARMSTATE_RESERVED": 255}
SERVOING_MODES = {"UNSPECIFIED_SERVOING_MODE": 0, "SINGLE_LEVEL_SERVOING": 2,
                  "LOW_LEVEL_SERVOING": 3, "BYPASS_SERVOING": 4}
SINGLE_LEVEL_SERVOING = SERVOING_MODES["SINGLE_LEVEL_SERVOING"]
# A few of Base_pb2.SubErrorCodes (abort and refusal reasons), real values
SUB_ERRORS = {"SUB_ERROR_NONE": 0, "METHOD_FAILED": 1, "INVALID_PARAM": 3,
              "CONTROL_JOINT_POSITION_LIMIT": 65}
TRAJECTORY_ERRORS = {"TRAJECTORY_ERROR_TYPE_UNSPECIFIED": 0,
                     "TRAJECTORY_ERROR_TYPE_OUTSIDE_WORKSPACE": 1,
                     "TRAJECTORY_ERROR_TYPE_ZERO_DISTANCE": 4,
                     "TRAJECTORY_ERROR_TYPE_JOINT_NO_MOTION": 4,
                     "TRAJECTORY_ERROR_TYPE_INVALID_JOINT_SPEED": 5,
                     "TRAJECTORY_ERROR_TYPE_INVALID_JOINT_POSITION": 11,
                     "TRAJECTORY_ERROR_TYPE_INVALID_JOINT_ACCELERATION": 7,
                     "TRAJECTORY_ERROR_TYPE_INVALID_CARTESIAN_ANGULAR_VELOCITY": 23}
CONTROL_MODES = {"ANGULAR_TRAJECTORY": 4, "CARTESIAN_TRAJECTORY": 5,
                 "CARTESIAN_WAYPOINT_TRAJECTORY": 12}
FRAMES = {"CARTESIAN_REFERENCE_FRAME_TOOL": 2, "CARTESIAN_REFERENCE_FRAME_BASE": 3}
SHAPES = {"UNSPECIFIED_SHAPE": 0, "CYLINDER": 1, "SPHERE": 2, "RECTANGULAR_PRISM": 3}
RESOLUTIONS = {"RESOLUTION_UNSPECIFIED": 0, "RESOLUTION_320x240": 1, "RESOLUTION_424x240": 2,
               "RESOLUTION_480x270": 3, "RESOLUTION_640x480": 4, "RESOLUTION_1280x720": 5,
               "RESOLUTION_1920x1080": 6}
SENSORS = {"SENSOR_UNSPECIFIED": 0, "SENSOR_COLOR": 1, "SENSOR_DEPTH": 2}
VISION = 2   # DeviceConfig_pb2.VISION


class KException(Exception):
    """kortex_api.Exceptions.KException.KException"""


class KServerException(KException):
    """The arm refused a request (kortex_api.Exceptions.KServerException)."""


class Enum:
    """A protobuf enum's Name()/Value() for the stand-in."""

    def __init__(self, values):
        self.values = dict(values)
        self.names = {v: k for k, v in self.values.items()}

    def Name(self, value):
        return self.names[value]

    def Value(self, name):
        return self.values[name]


class Msg:
    """A protobuf-like message: fields appear when touched, repeated fields grow
    with add()."""

    def __init__(self, **fields):
        self.__dict__["_items"] = []
        self.__dict__.update(fields)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        child = Msg()
        self.__dict__[name] = child
        return child

    def add(self):
        item = Msg()
        self._items.append(item)
        return item

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._items[i]

    def extend(self, values):            # a repeated scalar field (joint angles)
        self._items.extend(values)

    def append(self, value):
        self._items.append(value)


class FakeArm:
    """``end``/``abort``: the event values to notify with; the real Base_pb2's
    when the stand-in client is used with the real messages."""

    def __init__(self, end=ACTION_END, abort=ACTION_ABORT, refused=KServerException):
        self.END, self.ABORT, self.Refused = end, abort, refused
        self.move_s = 0.02
        self.abort_next = False
        self.abort_reason = "CONTROL_JOINT_POSITION_LIMIT"
        self.refuse_next = False
        self.hang = False
        self.object_at = None
        self.finger = 0.0
        self.finger_target = 0.0
        self.pose = [0.3, 0.0, 0.3, 180.0, 0.0, -90.0]  # the pose it reports and takes (fingers down, yaw 0)
        self.tool = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]      # the tool set on it (none: the flange)
        self.joints = [0.0, 344.0, 180.0, 214.0, 0.0, 310.0, 90.0]  # degrees, 7-DOF
        self.force = [0.0, 0.0, 0.0]
        self.actions, self.grips = [], []
        self.stops = 0
        self.callbacks = {}
        self._timer = None
        self._lock = threading.Lock()
        self.connected = False
        self.unreachable = False    # connect() is refused, as when the arm is off
        self.arm_state = "ARMSTATE_SERVOING_READY"   # or e.g. "ARMSTATE_IN_FAULT"
        self.fault_clears = True    # ClearFaults() brings a faulted arm back to ready
        self.firmware = "2.8.0"
        self.servoing = SINGLE_LEVEL_SERVOING
        self.reach = 0.9            # m from the base: farther is out of reach
        # The arm's own limits (the lab's Web App settings, 2026-11-30): joint moves
        # (deg/s), straight-line moves (m/s, deg/s).
        self.joint_speed_limit = 25.0
        # Joint position limits, as the lab's arm reports them in a refusal (2026-12-01:
        # joint 4, +-147.82 deg); the others not measured.
        self.position_limits = {3: 147.82}
        self.twist_linear_limit, self.twist_angular_limit = 0.1, 20.0
        self.twist, self.twists = None, []
        self._moved_at = None
        self.contact_z, self.contact_force = None, 20.0
        self.zones = []             # Msg(name=..., is_enabled=..., shape=Msg(...))
        self.vision = True
        self.intrinsics = {"sensor": SENSORS["SENSOR_COLOR"],
                           "resolution": RESOLUTIONS["RESOLUTION_1280x720"],
                           "fx": 653.7, "fy": 651.6, "cx": 642.1, "cy": 360.9,
                           "k1": 0.07, "k2": -0.16, "p1": 0.001, "p2": 0.002, "k3": 0.11}
        self.extrinsics = {"rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                           "translation": [-0.0275, -0.0096, 0.0]}

    def drop(self):
        self.object_at = None

    # ---- BaseClient ---------------------------------------------------------
    def SetServoingMode(self, mode):
        self.servoing = mode.servoing_mode

    def ClearFaults(self):
        self.cleared = getattr(self, "cleared", 0) + 1
        if self.arm_state == "ARMSTATE_IN_FAULT" and self.fault_clears:
            self.arm_state = "ARMSTATE_SERVOING_READY"

    def GetArmState(self):
        return Msg(active_state=ARM_STATES[self.arm_state])

    def GetServoingMode(self):
        return Msg(servoing_mode=self.servoing)

    def GetFirmwareBundleVersions(self):
        return Msg(main_bundle_version=self.firmware)

    def OnNotificationActionTopic(self, callback, options):
        handle = Msg(identifier=len(self.callbacks) + 1)
        self.callbacks[handle.identifier] = callback
        return handle

    def Unsubscribe(self, handle):
        self.callbacks.pop(handle.identifier, None)

    def _refuse(self):
        if self.refuse_next:
            self.refuse_next = False
            raise self.Refused("Server error name=ERROR_DEVICE, sub name=METHOD_FAILED")

    def _notify(self, event, reason="SUB_ERROR_NONE"):
        note = Msg(action_event=event, abort_details=SUB_ERRORS[reason])
        for cb in list(self.callbacks.values()):
            cb(note)

    def ExecuteAction(self, action):
        self._refuse()
        self.actions.append(action)
        pose = joints = None
        if _has(action, "reach_pose"):
            pose = _pose(action.reach_pose.target_pose)
        if _has(action, "reach_joint_angles"):
            angles = action.reach_joint_angles.joint_angles.joint_angles
            joints = [angles[i].value for i in range(len(angles))]
        self._start(pose, joints)

    def ExecuteActionFromReference(self, handle):
        self._refuse()
        self.actions.append(Msg(name="from reference", handle=handle))
        self._start()

    def ValidateWaypointList(self, trajectory):
        errors = []
        for k in range(len(trajectory.waypoints)):
            w = trajectory.waypoints[k]
            if _has(w, "angular_waypoint"):
                # A joint move: refused with no time, too fast for the limit (the
                # mean speed of the largest turn against it: the real arm's peak is
                # higher, by a profile the stand-in does not model).
                a = w.angular_waypoint
                if not a.duration > 0:
                    raise self.Refused("Server error name=ERROR_DEVICE, sub name=METHOD_FAILED "
                                       "=> Duration must be greater than zero")
                # A joint past its limit now: every move refused, whatever the target
                # (the real arm, out of Kinova's retract posture).
                past = [(j, (self.joints[j] + 180.0) % 360.0 - 180.0, lim)
                        for j, lim in self.position_limits.items()
                        if abs((self.joints[j] + 180.0) % 360.0 - 180.0) > lim]
                if past:
                    j, value, lim = past[0]
                    errors.append(Msg(error_type=TRAJECTORY_ERRORS["TRAJECTORY_ERROR_TYPE_INVALID_JOINT_POSITION"],
                                      waypoint_index=k, error_value=self.joints[j], min_value=-lim,
                                      max_value=lim,
                                      message="Invalid Joint Position - Provided Waypoints Lead to "
                                              "Go Over Position Limits on Actuator (%d) and "
                                              "Segment (0)." % j))
                    continue
                turn = max(abs((float(a.angles[i]) - q + 180.0) % 360.0 - 180.0)
                           for i, q in enumerate(self.joints))
                if turn == 0.0:
                    errors.append(Msg(error_type=TRAJECTORY_ERRORS["TRAJECTORY_ERROR_TYPE_ZERO_DISTANCE"],
                                      waypoint_index=k, message="no motion", error_value=0.0,
                                      max_value=0.0))
                elif turn / a.duration > self.joint_speed_limit:
                    errors.append(Msg(error_type=TRAJECTORY_ERRORS["TRAJECTORY_ERROR_TYPE_INVALID_JOINT_SPEED"],
                                      waypoint_index=k, message="too fast",
                                      error_value=turn / a.duration, max_value=self.joint_speed_limit))
                continue
            p = w.cartesian_waypoint.pose
            if (p.x ** 2 + p.y ** 2 + p.z ** 2) ** 0.5 > self.reach:
                errors.append(Msg(error_type=TRAJECTORY_ERRORS["TRAJECTORY_ERROR_TYPE_OUTSIDE_WORKSPACE"],
                                  waypoint_index=k, message=""))
        return Msg(trajectory_error_report=Msg(trajectory_error_elements=errors))

    def ExecuteWaypointTrajectory(self, trajectory):
        self._refuse()
        self.actions.append(trajectory)
        last = trajectory.waypoints[len(trajectory.waypoints) - 1]
        self._start(_pose(last.cartesian_waypoint.pose))

    def ComputeInverseKinematics(self, data):
        p = data.cartesian_pose
        if (p.x ** 2 + p.y ** 2 + p.z ** 2) ** 0.5 > self.reach:
            raise self.Refused("Server error name=ERROR_DEVICE, sub name=METHOD_FAILED => "
                               "no solution")
        self.ik_requests = getattr(self, "ik_requests", []) + [data]
        guess = data.guess.joint_angles
        return Msg(joint_angles=[Msg(value=guess[i].value + 1.0) for i in range(len(guess))])

    def SendTwistCommand(self, command):
        self._refuse()
        self._advance()
        t = command.twist
        self.twists.append(command)
        self.twist = [t.linear_x, t.linear_y, t.linear_z]

    def _advance(self):
        """Move the flange along the twist since the last look."""
        import time
        now = time.monotonic()
        with self._lock:
            if self.twist is not None and self._moved_at is not None:
                dt = now - self._moved_at
                self.pose = [self.pose[i] + self.twist[i] * dt for i in range(3)] + self.pose[3:]
                if self.contact_z is not None and self.pose[2] <= self.contact_z:
                    self.pose[2] = self.contact_z
                    self.force = [0.0, 0.0, self.contact_force]
                    self.twist = [0.0, 0.0, 0.0]
            if self.contact_z is not None and self.pose[2] > self.contact_z:
                self.force = [0.0, 0.0, 0.0]        # lifted off what it touched
            self._moved_at = now

    def ReadAllProtectionZones(self):
        return Msg(protection_zones=list(self.zones))

    # ---- DeviceManagerClient, VisionConfigClient ----------------------------------
    def ReadAllDevices(self):
        handles = [Msg(device_type=VISION, device_identifier=3)] if self.vision else []
        return Msg(device_handle=handles)

    def GetIntrinsicParameters(self, which, device_id):
        i = self.intrinsics
        self.intrinsics_asked = (which.sensor, device_id)
        return Msg(sensor=which.sensor, resolution=i["resolution"], focal_length_x=i["fx"],
                   focal_length_y=i["fy"], principal_point_x=i["cx"], principal_point_y=i["cy"],
                   distortion_coeffs=Msg(**{k: i[k] for k in ("k1", "k2", "p1", "p2", "k3")}))

    def GetExtrinsicParameters(self, device_id):
        self.extrinsics_asked = device_id
        r, t = self.extrinsics["rotation"], self.extrinsics["translation"]
        rows = {f"row{i + 1}": Msg(**{f"column{j + 1}": r[i][j] for j in range(3)}) for i in range(3)}
        return Msg(rotation=Msg(**rows), translation=Msg(t_x=t[0], t_y=t[1], t_z=t[2]))

    def _start(self, pose=None, joints=None):
        if self.hang:
            return
        abort, self.abort_next = self.abort_next, False

        def finish():
            with self._lock:
                self._timer = None
            if not abort and pose is not None:
                self.pose = list(pose)
            if not abort and joints is not None:
                self.joints = list(joints)
            if abort:
                self._notify(self.ABORT, self.abort_reason)
            else:
                self._notify(self.END)

        with self._lock:
            self._timer = threading.Timer(self.move_s, finish)
            self._timer.start()

    def ReadAllActions(self, kind):
        return Msg(action_list=[Msg(name="Home", handle="home-handle")])

    def Stop(self):
        self._advance()
        self.twist = None
        self.stops += 1
        with self._lock:
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
            self._notify(self.ABORT)

    def SendGripperCommand(self, command):
        self._refuse()
        value = command.gripper.finger[0].value
        if getattr(command, "mode", GRIPPER_POSITION) == GRIPPER_SPEED:
            # As Kortex's: a positive speed opens, a negative one closes, 0 stops.
            self.speed_grips = getattr(self, "speed_grips", []) + [value]
            self.finger_target = self.finger if value == 0 else (0.0 if value > 0 else 1.0)
            return
        self.grips.append(value)
        self.finger_target = value

    def GetMeasuredGripperMovement(self, request):
        target = self.finger_target
        if self.object_at is not None and target > self.object_at:
            target = self.object_at if self.finger <= self.object_at else self.finger
        step = max(-0.1, min(0.1, target - self.finger))
        self.finger += step
        measure = Msg()
        measure.finger.add().value = self.finger
        return measure

    # ---- ControlConfigClient ------------------------------------------------
    def GetAllKinematicSoftLimits(self):
        return Msg(kinematic_limits_list=[
            Msg(control_mode=CONTROL_MODES["CARTESIAN_TRAJECTORY"],
                twist_linear=self.twist_linear_limit, twist_angular=0.0),
            Msg(control_mode=CONTROL_MODES["CARTESIAN_WAYPOINT_TRAJECTORY"],
                twist_linear=self.twist_linear_limit, twist_angular=self.twist_angular_limit)])

    def GetToolConfiguration(self):
        t = self.tool
        return Msg(tool_transform=Msg(x=t[0], y=t[1], z=t[2], theta_x=t[3], theta_y=t[4],
                                      theta_z=t[5]))

    # ---- BaseCyclicClient ---------------------------------------------------
    def RefreshFeedback(self):
        self._advance()
        p, f = self.pose, self.force
        return Msg(actuators=[Msg(position=q) for q in self.joints], base=Msg(tool_pose_x=p[0], tool_pose_y=p[1], tool_pose_z=p[2],
                            tool_pose_theta_x=p[3], tool_pose_theta_y=p[4],
                            tool_pose_theta_z=p[5], tool_external_wrench_force_x=f[0],
                            tool_external_wrench_force_y=f[1],
                            tool_external_wrench_force_z=f[2]))


def _pose(p):
    return [p.x, p.y, p.z, p.theta_x, p.theta_y, p.theta_z]


def _has(message, field):
    """Whether a field was set, on a stand-in or a real protobuf message."""
    if isinstance(message, Msg):
        return field in message.__dict__
    return message.HasField(field)


def _modules(fake):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    class TCPTransport:
        def connect(self, ip, port):
            if fake.unreachable:
                raise ConnectionRefusedError(111, "Connection refused")
            fake.connected, fake.address = True, (ip, port)

        def disconnect(self):
            fake.connected = False

    class RouterClient:
        def __init__(self, transport, callback):
            pass

        @staticmethod
        def basicErrorCallback(exception):
            pass

    class SessionManager:
        def __init__(self, router):
            pass

        def CreateSession(self, info):
            fake.session = info

        def CloseSession(self, options=None):
            fake.session = None

    def message(name):
        return type(name, (Msg,), {})

    base_pb2 = mod("kortex_api.autogen.messages.Base_pb2",
                   ACTION_START=ACTION_START, ACTION_END=ACTION_END,
                   ACTION_ABORT=ACTION_ABORT, SINGLE_LEVEL_SERVOING=SINGLE_LEVEL_SERVOING,
                   GRIPPER_SPEED=GRIPPER_SPEED, GRIPPER_POSITION=GRIPPER_POSITION,
                   REACH_JOINT_ANGLES=REACH_JOINT_ANGLES, ServoingMode=Enum(SERVOING_MODES),
                   JOINT_CONSTRAINT_SPEED=2,       # the real Base_pb2's value (2.8.0)
                   JOINT_CONSTRAINT_DURATION=1,
                   SubErrorCodes=Enum(SUB_ERRORS), TrajectoryErrorType=Enum(TRAJECTORY_ERRORS),
                   **TRAJECTORY_ERRORS,
                   ShapeType=Enum(SHAPES), **FRAMES,
                   **{n: message(n) for n in ("Action", "GripperCommand", "GripperRequest",
                                              "ServoingModeInformation", "NotificationOptions",
                                              "RequestedActionType", "ActionNotification",
                                              "IKData", "WaypointList", "TwistCommand")})
    common_pb2 = mod("kortex_api.autogen.messages.Common_pb2", ArmState=Enum(ARM_STATES))
    control_config_pb2 = mod("kortex_api.autogen.messages.ControlConfig_pb2", **CONTROL_MODES)
    device_config_pb2 = mod("kortex_api.autogen.messages.DeviceConfig_pb2", VISION=VISION)
    vision_config_pb2 = mod("kortex_api.autogen.messages.VisionConfig_pb2",
                            Resolution=Enum(RESOLUTIONS), Sensor=Enum(SENSORS), **SENSORS,
                            SensorIdentifier=message("SensorIdentifier"))
    session_pb2 = mod("kortex_api.autogen.messages.Session_pb2",
                      CreateSessionInfo=message("CreateSessionInfo"))
    return {
        "kortex_api": mod("kortex_api"),
        "kortex_api.TCPTransport": mod("kortex_api.TCPTransport", TCPTransport=TCPTransport),
        "kortex_api.RouterClient": mod("kortex_api.RouterClient", RouterClient=RouterClient,
                                       RouterClientSendOptions=message("RouterClientSendOptions")),
        "kortex_api.Exceptions": mod("kortex_api.Exceptions"),
        "kortex_api.Exceptions.KException": mod("kortex_api.Exceptions.KException",
                                                KException=KException),
        "kortex_api.Exceptions.KServerException": mod(
            "kortex_api.Exceptions.KServerException", KServerException=KServerException),
        "kortex_api.SessionManager": mod("kortex_api.SessionManager",
                                         SessionManager=SessionManager),
        "kortex_api.autogen": mod("kortex_api.autogen"),
        "kortex_api.autogen.client_stubs": mod("kortex_api.autogen.client_stubs"),
        "kortex_api.autogen.client_stubs.BaseClientRpc": mod(
            "kortex_api.autogen.client_stubs.BaseClientRpc", BaseClient=lambda router: fake),
        "kortex_api.autogen.client_stubs.BaseCyclicClientRpc": mod(
            "kortex_api.autogen.client_stubs.BaseCyclicClientRpc",
            BaseCyclicClient=lambda router: fake),
        "kortex_api.autogen.client_stubs.ControlConfigClientRpc": mod(
            "kortex_api.autogen.client_stubs.ControlConfigClientRpc",
            ControlConfigClient=lambda router: fake),
        "kortex_api.autogen.client_stubs.DeviceManagerClientRpc": mod(
            "kortex_api.autogen.client_stubs.DeviceManagerClientRpc",
            DeviceManagerClient=lambda router: fake),
        "kortex_api.autogen.client_stubs.VisionConfigClientRpc": mod(
            "kortex_api.autogen.client_stubs.VisionConfigClientRpc",
            VisionConfigClient=lambda router: fake),
        "kortex_api.autogen.messages": mod("kortex_api.autogen.messages",
                                           Base_pb2=base_pb2, Session_pb2=session_pb2,
                                           Common_pb2=common_pb2,
                                           ControlConfig_pb2=control_config_pb2,
                                           DeviceConfig_pb2=device_config_pb2,
                                           VisionConfig_pb2=vision_config_pb2),
        "kortex_api.autogen.messages.DeviceConfig_pb2": device_config_pb2,
        "kortex_api.autogen.messages.VisionConfig_pb2": vision_config_pb2,
        "kortex_api.autogen.messages.Base_pb2": base_pb2,
        "kortex_api.autogen.messages.Session_pb2": session_pb2,
        "kortex_api.autogen.messages.Common_pb2": common_pb2,
        "kortex_api.autogen.messages.ControlConfig_pb2": control_config_pb2,
    }


@contextlib.contextmanager
def standin():
    """Replace kortex_api with the stand-in while the block runs; yields FakeArm."""
    fake = FakeArm()
    saved = {k: v for k, v in sys.modules.items() if k == "kortex_api" or k.startswith("kortex_api.")}
    for k in saved:
        del sys.modules[k]
    sys.modules.update(_modules(fake))
    try:
        yield fake
    finally:
        for k in [k for k in sys.modules if k == "kortex_api" or k.startswith("kortex_api.")]:
            del sys.modules[k]
        sys.modules.update(saved)
