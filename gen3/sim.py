"""A simulated Gen3 7-DOF with its Robotiq 2F-140 and vision module (MuJoCo), behind
the same interface as the real arm: make_arm("sim").

    from gen3 import make_arm
    with make_arm("sim") as arm:                         # real time; time_scale=None: flat out
        arm.add_box("cube", size=[0.04, 0.04, 0.04], pos=[0.45, 0.0])   # resting on the table
        arm.move_to([0.45, 0.0, 0.10], yaw=0.0)
        arm.set_gripper(0.0)
        ...

What it is for: code that drives the arm and looks through its camera runs here
unchanged, before and between sessions on the arm. What it is not: a check of
anything about the real arm. The angle convention, the gripper's readings, the
force estimate's noise, the cameras' offsets and the depth's quality are the
model's here, and are to be measured on the arm (README, "Before trusting it").

The world: the arm stands at ``base`` (the caller's frame is the world's) on a
table whose top is level with the base, ``table`` = ((x min, x max), (y min,
y max)) around it. Objects: add_box, add_cylinder (free bodies with mass);
object_pose() is where one really is, for checking what perception found.

How it moves, after the arm's own controller (the Kortex API's high-level
actions): every target is solved along the whole way before the arm moves, and
a path that leaves the arm's reach, would swing through a singularity or enters
a protection zone is refused (False, unmoved, ``last_error``).

    reach, move_to    the flange in a straight line at ``speed``, ``turn_speed_deg``
    move_joints, home, rest    in joint space at ``joint_speed_deg``
    follow            the poses in turn, stopping at each (``blend`` is not simulated)
    send_twist, move_until_contact    a velocity until stop()
    set_gripper       the 2F-140's position actuator; the fingers stop on what is
                      between them, and holding() reads where they stopped

The joints are position servos with the arm's weight compensated, as the real
controller does, so the arm pushes on what it meets with bounded force; a motion
whose joints fall far behind (blocked) is aborted. tool_force() is the contact
force on the hand, plus ``force_noise``.

Time: with ``time_scale`` (1: real time) physics runs in a thread at that pace;
with None it runs only while a call waits (a motion, the gripper, sleep()),
stepped by that call as fast as it can: exact and repeatable, for tests and
trials, but a twist then moves only while something waits. Waits and timeouts
are in simulated time.

Cameras: colour and depth, rendered where gen3.camera.CAMERA_MOUNTS puts them,
at the vision module's default sizes and fields of view (Kinova's default
calibrations); camera_intrinsics() describes the render exactly. The depth has
the D410's errors (``depth_noise`` 1; 0 for perfect depth): the thesis's sensor
model. color_stream() and depth_stream() behave like the real streams.
"""

import math
import os
import threading
import time
from typing import Optional, Sequence

import numpy as np

from gen3.arm import Arm, Cancelled
from gen3.camera import CAMERA_MOUNTS, MIN_DEPTH, _Latest, mount_matrix, pose_matrix
from gen3.kortex import REST_7DOF        # the rest posture (rad), as on the arm
from gen3.poses import (TCP_OFFSET, YAW_OFFSET_DEG, angles, flange_from_grip, grip_from_flange,
                        joint_degrees)

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
TIMESTEP, SUBSTEPS = 0.002, 5
CONTROL_DT = TIMESTEP * SUBSTEPS          # s, one control tick
HOME_DEG = (0.0, 15.0, 180.0, 230.0, 0.0, 55.0, 90.0)   # Kinova's factory Home, 7-DOF arm
FLANGE_SITE = "pinch_site"                # the arm model's end_effector_link
FLANGE_IN_BRACELET = ((0.0, 0.0, -0.061525), (0.0, 1.0, 0.0, 0.0))   # pos, quat (the model's pinch_site)
FINGER_JOINT = "gripper/right_driver_joint"
FINGER_CLOSED = 0.7                       # rad, the 2F-140's driving joint closed all the way
GRIPPER_ACTUATOR = "gripper/fingers_actuator"
# The vision module's default streams: width, height, focal length (px), from
# Kinova's default calibrations (ros2_kortex_vision: colour 1280x720, depth 480x270).
CAMERAS = {"color": (1280, 720, 1298.6), "depth": (480, 270, 360.0)}
FAR = 4.0                                 # m: no depth beyond
STEP_M, STEP_DEG = 0.005, 2.0             # a straight line is solved at least this finely
MAX_JOINT_STEP = 0.35                     # rad between neighbouring solutions: a flip
BEHIND = 0.2                              # rad behind the target: blocked


def _rot_log(r: np.ndarray) -> np.ndarray:
    """Axis times angle of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(r) - 1) / 2))
    theta = math.acos(c)
    if theta < 1e-9:
        return np.zeros(3)
    if theta > math.pi - 1e-6:          # a half turn: the axis from the symmetric part
        axis = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0.0))
        k = int(np.argmax(axis))
        for j in range(3):
            if j != k and r[k, j] + r[j, k] < 0:
                axis[j] = -axis[j]
        return axis / np.linalg.norm(axis) * theta
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return w / (2 * math.sin(theta)) * theta


def _rot_exp(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * kx @ kx


def _capped(vector, limit) -> np.ndarray:
    v = np.asarray(vector, dtype=float)
    n = float(np.linalg.norm(v))
    return v * (limit / n) if n > limit else v


class _Plan:
    """Joint targets over time: segments of solved postures, each eased in and out
    over its duration (the arm stops at the end of each)."""

    def __init__(self, segments, t0: float):
        self.segments = [(np.asarray(qs, dtype=float), max(float(d), CONTROL_DT))
                         for qs, d in segments]
        self.t0, self.result = t0, None
        self.duration = sum(d for _, d in self.segments)
        self.final = self.segments[-1][0][-1]

    def at(self, t: float) -> np.ndarray:
        for qs, d in self.segments:
            if t <= d:
                s = min(max(t / d, 0.0), 1.0)
                s = s * s * (3 - 2 * s)
                x = s * (len(qs) - 1)
                i = min(int(x), len(qs) - 2) if len(qs) > 1 else 0
                return qs[i] + (x - i) * (qs[i + 1] - qs[i]) if len(qs) > 1 else qs[0]
            t -= d
        return self.final


class _D410:
    """The Gen3 vision module's depth errors on a perfect depth picture, from the
    diploma thesis's sensor model (takeover_kinova/sensor.py, StereoDepth): noise
    growing with the square of the distance (stereo; half shared by neighbouring
    pixels), holes at jumps in depth and in patches with nothing to match, nothing
    nearer than 0.18 m. One frame, as the stream gives it."""

    C = 0.1 / (253.0 * 0.055)          # sigma = C z^2 (m) at scale 1

    def __init__(self, scale: float, holes: float = 0.03, seed: int = 0):
        self.scale, self.holes = scale, holes
        self.rng = np.random.default_rng(seed)

    def corrupt(self, depth: np.ndarray) -> np.ndarray:
        import cv2
        h, w = depth.shape
        shared = cv2.GaussianBlur(self.rng.standard_normal((h, w)), (0, 0), 3.0)
        shared /= max(float(shared.std()), 1e-9)
        own = self.rng.standard_normal((h, w))
        sigma = self.scale * self.C * np.square(np.nan_to_num(depth, nan=0.0))
        out = depth + sigma * (math.sqrt(0.5) * own + math.sqrt(0.5) * shared)
        jump = np.zeros((h, w), np.uint8)
        jump[:, 1:] |= (np.abs(np.diff(depth, axis=1)) > 0.01).astype(np.uint8)
        jump[1:, :] |= (np.abs(np.diff(depth, axis=0)) > 0.01).astype(np.uint8)
        out[cv2.dilate(jump, np.ones((3, 3), np.uint8)).astype(bool)] = np.nan
        if self.holes > 0:
            blobs = cv2.GaussianBlur(self.rng.standard_normal((h, w)), (0, 0), 8.0)
            out[blobs > np.quantile(blobs, 1.0 - self.holes)] = np.nan
        return out


class _SimStream(_Latest):
    """A camera stream of the simulation, like gen3.camera's: rendered in a thread
    at ``hz`` (wall clock)."""

    def __init__(self, arm: "SimArm", sensor: str, hz: float):
        super().__init__()
        self.arm, self.sensor, self.hz = arm, sensor, hz
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        try:
            while self.alive:
                if not self.arm._running:
                    self.error = "the simulation is not running"
                    time.sleep(0.05)
                    continue
                try:
                    self._put(self.arm.render(self.sensor))
                except Exception as e:      # noqa: BLE001 - reported, and tried again
                    self.error = f"rendering failed: {e}"
                time.sleep(1.0 / self.hz)
        finally:
            # A renderer's GL context belongs to the thread that made it: closed
            # here, not by the garbage collector in another thread.
            self.arm._release_renderers()

    def close(self):
        super().close()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)


class SimArm(Arm):

    def __init__(self, base: Sequence[float] = (0.0, 0.0, 0.0), speed: float = 0.10,
                 turn_speed_deg: float = 30.0, joint_speed_deg: float = 30.0,
                 move_timeout_s: float = 30.0, holding_range: Sequence[float] = (0.05, 0.90),
                 gripper_timeout_s: float = 5.0, rest: Sequence[float] = REST_7DOF,
                 yaw_offset_deg: float = YAW_OFFSET_DEG,
                 table: Sequence[Sequence[float]] = ((-0.30, 0.90), (-0.60, 0.60)),
                 zones: Sequence[dict] = (), time_scale: Optional[float] = 1.0,
                 depth_noise: float = 1.0, force_noise: float = 0.3, seed: int = 0,
                 camera_hz: float = 15.0, scene: Optional[Sequence[dict]] = None,
                 color_camera: Optional[dict] = None, light: str = "spot",
                 **kortex_options):
        """The options the real arm takes mean the same here. ``kortex_options``
        (ip, username, ...) are taken and ignored, so a script can switch backends
        with one word. ``zones``: protection zones, axis-aligned boxes {"name",
        "origin" (centre), "dimensions", "enabled"} in the world frame.

        A particular bench instead of the default table: ``scene``, the fixed shapes
        to build ({"name", "type": "box" | "cylinder", "size" (MuJoCo's: half
        sizes; radius and half height), "pos", "rgba", "collide" (default True)},
        world frame) with the floor at ``floor_z`` of the first that gives one, else
        0.75 below the base; ``color_camera``, a real camera's calibration
        ({"width", "height", "fx", "fy", "cx", "cy"}: the colour camera then renders
        with that lens, its optical centre where the calibration has it); ``light``,
        "spot" (the default: one over the table) or "even" (light from above, the
        same everywhere: a room's ceiling lights)."""
        import mujoco
        self.mj = mujoco
        self.base = np.asarray(base, dtype=float)
        self.speed, self.turn_speed_deg = speed, turn_speed_deg
        self.joint_speed_deg, self.move_timeout_s = joint_speed_deg, move_timeout_s
        self.holding_range, self.gripper_timeout_s = tuple(holding_range), gripper_timeout_s
        self.rest_posture, self.yaw_offset_deg = list(rest), yaw_offset_deg
        self.tcp_offset = TCP_OFFSET          # until the model is built: then its own
        self.table = tuple(tuple(map(float, r)) for r in table)
        self.zones = [dict(z, enabled=z.get("enabled", True)) for z in zones]
        self.time_scale, self.camera_hz = time_scale, camera_hz
        self.scene = [dict(g) for g in scene] if scene else None
        self.color_camera = dict(color_camera) if color_camera else None
        self.light = light
        self.force_noise = force_noise
        self.rng = np.random.default_rng(seed)
        self._depth_errors = _D410(depth_noise, seed=seed) if depth_noise > 0 else None
        self.last_error = None
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._running, self._thread = False, None
        self._plan, self._twist, self._twist_error = None, None, None
        self._generation, self._local = 0, threading.local()
        self._objects = {}
        self._streams = []
        self._viewer, self._synced = None, 0.0
        self._build()

    # ---- the model ------------------------------------------------------------------
    def _build(self):
        mj = self.mj
        arm = mj.MjSpec.from_file(os.path.join(MODELS, "kinova_gen3", "gen3.xml"))
        gripper = mj.MjSpec.from_file(os.path.join(MODELS, "robotiq_2f140", "2f140.xml"))
        arm.option.timestep = TIMESTEP
        arm.option.cone = mj.mjtCone.mjCONE_ELLIPTIC        # holding by friction
        arm.option.impratio = 10
        links = [body.name for body in arm.bodies[1:]]       # a chain, base outwards
        for a, b in zip(links, links[1:]):
            arm.add_exclude(bodyname1=a, bodyname2=b)
        for name in links[1:]:
            arm.body(name).gravcomp = 1.0                    # the controller carries the weight
        bracelet = arm.body("bracelet_link")
        pos, quat = FLANGE_IN_BRACELET
        # On end_effector_link unrotated, as kortex_description's robotiq gripper macros:
        # the fingers close along the flange's x, as on the lab's arm (2026-11-24).
        mount = bracelet.add_site(name="gripper_mount", pos=list(pos), quat=list(quat))
        mount.attach_body(gripper.body("base_mount"), "gripper/", "")
        for body in arm.bodies:
            if body.name.startswith("gripper/"):
                body.gravcomp = 1.0
        flange = np.eye(4)
        flange[:3, :3] = _quat_matrix(quat)
        flange[:3, 3] = pos
        optical_to_mujoco = np.diag([1.0, -1.0, -1.0, 1.0])  # MuJoCo cameras look along -z, y up
        for sensor, (w, h, f) in CAMERAS.items():
            m = flange @ mount_matrix(sensor) @ optical_to_mujoco
            q = np.zeros(4)
            mj.mju_mat2Quat(q, m[:3, :3].flatten())
            camera = bracelet.add_camera(name=f"vision_{sensor}", pos=m[:3, 3].tolist(),
                                         quat=q.tolist(),
                                         fovy=math.degrees(2 * math.atan(h / 2 / f)),
                                         resolution=[w, h])
            if sensor == "color" and self.color_camera:
                c = self.color_camera
                cw, ch = int(c["width"]), int(c["height"])
                camera.resolution = [cw, ch]
                camera.sensor_size = [cw * 1e-6, ch * 1e-6]       # 1 um pixels: scale only
                camera.focal_pixel = [float(c["fx"]), float(c["fy"])]
                # MuJoCo's principal point, from the picture's middle, both offsets
                # towards its top left (measured on the render, 2026-11-30).
                camera.principal_pixel = [cw / 2 - float(c["cx"]), ch / 2 - float(c["cy"])]
        sizes = [(w, h) for w, h, _ in CAMERAS.values()]
        if self.color_camera:
            sizes.append((int(self.color_camera["width"]), int(self.color_camera["height"])))
        arm.visual.global_.offwidth = max(w for w, _ in sizes)
        arm.visual.global_.offheight = max(h for _, h in sizes)

        bx, by, bz = self.base
        arm.body("base_link").pos = [bx, by, bz]
        world = arm.worldbody
        (x0, x1), (y0, y1) = self.table
        if self.light == "even":
            # No hard shadows: a directional light's over the whole floor came out
            # speckled, and a room's ceiling light is diffuse.
            world.add_light(pos=[bx + (x0 + x1) / 2, by, bz + 1.6], dir=[0.1, 0.1, -1],
                            diffuse=[0.75, 0.75, 0.75], castshadow=False,
                            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
        else:
            world.add_light(pos=[bx + (x0 + x1) / 2, by, bz + 1.6], dir=[0, 0, -1],
                            diffuse=[0.8, 0.8, 0.8], castshadow=True)
        world.add_light(pos=[bx - 0.8, by - 1.0, bz + 1.2], dir=[0.5, 0.6, -0.6],
                        diffuse=[0.3, 0.3, 0.3])
        floor_z = next((float(g["floor_z"]) for g in (self.scene or []) if "floor_z" in g),
                       bz - 0.75)
        world.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                       pos=[bx, by, floor_z], rgba=[0.55, 0.55, 0.55, 1])
        if self.scene is None:
            world.add_geom(name="table", type=mj.mjtGeom.mjGEOM_BOX,
                           size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.375],
                           pos=[bx + (x0 + x1) / 2, by + (y0 + y1) / 2, bz - 0.375],
                           rgba=[0.62, 0.48, 0.32, 1], friction=[0.8, 0.01, 0.001])
        types = {"box": mj.mjtGeom.mjGEOM_BOX, "cylinder": mj.mjtGeom.mjGEOM_CYLINDER}
        for k, g in enumerate(self.scene or []):
            if g.get("type") not in types:
                continue
            collide = g.get("collide", True)
            world.add_geom(name=g.get("name", f"scene_{k}"), type=types[g["type"]],
                           size=list(map(float, g["size"])), pos=list(map(float, g["pos"])),
                           rgba=list(map(float, g.get("rgba", (0.6, 0.6, 0.6, 1)))),
                           friction=[0.8, 0.01, 0.001], contype=1 if collide else 0,
                           conaffinity=1 if collide else 0)
        for k, zone in enumerate(self.zones):
            if zone["enabled"]:
                world.add_geom(name=f"zone_{k}", type=mj.mjtGeom.mjGEOM_BOX,
                               size=[d / 2 for d in zone["dimensions"]], pos=list(zone["origin"]),
                               rgba=[1.0, 0.2, 0.2, 0.15], contype=0, conaffinity=0, group=1)
        self._spec = arm
        self.model = arm.compile()
        self.data = mj.MjData(self.model)
        self._index()
        # The grip point: the model's fingertips closed all the way (its pinch site),
        # as far out along the flange's z as the model puts them.
        mj.mj_forward(self.model, self.data)
        flange = self.data.site(FLANGE_SITE)
        self.tcp_offset = float((self.data.site("gripper/pinch").xpos - flange.xpos)
                                @ flange.xmat.reshape(3, 3)[:, 2])
        q = self._joint_goal(HOME_DEG, np.zeros(len(self._arm_q)))
        self.data.qpos[self._arm_q] = q
        self.data.ctrl[self._arm_u] = q
        self._q_target = q.copy()
        mj.mj_forward(self.model, self.data)

    def _index(self):
        mj, m = self.mj, self.model
        joints = []
        while mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"joint_{len(joints) + 1}") >= 0:
            joints.append(f"joint_{len(joints) + 1}")
        self._arm_q = np.array([m.joint(j).qposadr[0] for j in joints])
        self._arm_v = np.array([m.joint(j).dofadr[0] for j in joints])
        self._arm_u = np.array([m.actuator(j).id for j in joints])
        self._limited = np.array([bool(m.joint(j).limited[0]) for j in joints])
        self._ranges = np.array([m.joint(j).range for j in joints])
        self._site = m.site(FLANGE_SITE).id
        self._finger_q = m.joint(FINGER_JOINT).qposadr[0]
        self._grip_u = m.actuator(GRIPPER_ACTUATOR).id
        self._hand = {m.body(i).id for i in range(m.nbody)
                      if m.body(i).name.startswith("gripper/") or m.body(i).name == "bracelet_link"}
        # What may not touch the bench: the arm's links past its base, and the
        # gripper. The bench: the fixed shapes of the world (table, desks, plate).
        base = m.body("base_link").id
        moving = set()
        for i in range(m.nbody):
            a = i
            while a > 0 and a != base:
                a = int(m.body_parentid[a])
            if a == base and i != base:
                moving.add(i)
        self._moving = moving
        self._bench = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0}

    # ---- objects ----------------------------------------------------------------------
    def add_box(self, name: str, size: Sequence[float], pos: Sequence[float], yaw: float = 0.0,
                mass: float = 0.1, rgba=(0.8, 0.25, 0.2, 1.0), friction: float = 0.9) -> None:
        """A box ``size`` (full lengths, m) at ``pos``: its centre, or [x, y] to rest
        it on the table; turned ``yaw`` (rad) about the vertical."""
        self._add(name, self.mj.mjtGeom.mjGEOM_BOX, [s / 2 for s in size], size[2], pos, yaw,
                  mass, rgba, friction)

    def add_cylinder(self, name: str, radius: float, height: float, pos: Sequence[float],
                     mass: float = 0.1, rgba=(0.2, 0.4, 0.8, 1.0), friction: float = 0.9) -> None:
        """An upright cylinder at ``pos`` (its centre, or [x, y] on the table)."""
        self._add(name, self.mj.mjtGeom.mjGEOM_CYLINDER, [radius, height / 2], height, pos, 0.0,
                  mass, rgba, friction)

    def add_compound(self, name: str, geoms: Sequence[dict], pos: Sequence[float],
                     yaw: float = 0.0, free: bool = True, friction: float = 0.9) -> None:
        """An object made of several shapes (a ring of boxes around a hole, a base
        with a pole), at ``pos`` (its frame's origin). Each geom: {"type": "box" or
        "cylinder", "size": half sizes as MuJoCo takes them, "pos" and "quat" in the
        object's frame (optional), "rgba", "density" (kg/m3) or "mass"}. ``free``:
        a body that can be picked up; False: fixed to the table (a fixture)."""
        if name in self._objects:
            raise ValueError(f"there is already an object named {name!r}")
        kinds = {"box": self.mj.mjtGeom.mjGEOM_BOX, "cylinder": self.mj.mjtGeom.mjGEOM_CYLINDER}
        pos = [float(v) for v in pos]
        quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        with self._lock:
            body = self._spec.worldbody.add_body(name=name, pos=pos, quat=quat)
            if free:
                body.add_freejoint(name=name)
            for k, g in enumerate(geoms):
                extra = {"density": float(g["density"])} if "density" in g else \
                    {"mass": float(g.get("mass", 0.01))}
                body.add_geom(name=f"{name}_{k}", type=kinds[g["type"]],
                              size=list(g["size"]) + [0.0] * (3 - len(g["size"])),
                              pos=list(g.get("pos", (0, 0, 0))),
                              quat=list(g.get("quat", (1, 0, 0, 0))),
                              rgba=list(g.get("rgba", (0.7, 0.7, 0.7, 1.0))),
                              friction=[friction, 0.01, 0.001], condim=4, **extra)
            self._recompile()
            if free:
                j = self.model.joint(name)
                self.data.qpos[j.qposadr[0]:j.qposadr[0] + 7] = [*pos, *quat]
                self.data.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0.0
            self.mj.mj_forward(self.model, self.data)
            self._objects[name] = body

    def _add(self, name, kind, size, height, pos, yaw, mass, rgba, friction):
        if name in self._objects:
            raise ValueError(f"there is already an object named {name!r}")
        pos = [float(pos[0]), float(pos[1]),
               float(pos[2]) if len(pos) > 2 else self.base[2] + height / 2 + 0.0005]
        with self._lock:
            body = self._spec.worldbody.add_body(
                name=name, pos=pos, quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            body.add_freejoint(name=name)
            body.add_geom(name=name, type=kind, size=list(size) + [0.0] * (3 - len(size)),
                          mass=mass, rgba=list(rgba), friction=[friction, 0.01, 0.001], condim=4)
            self._recompile()
            # A new free body starts where it was put, at rest.
            j = self.model.joint(name)
            self.data.qpos[j.qposadr[0]:j.qposadr[0] + 7] = [*pos, math.cos(yaw / 2), 0, 0,
                                                             math.sin(yaw / 2)]
            self.data.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0.0
            self.mj.mj_forward(self.model, self.data)
            self._objects[name] = body

    def place_object(self, name: str, pos: Sequence[float], yaw: float = 0.0,
                     angles_deg: Optional[Sequence[float]] = None) -> None:
        """Put an object that can be picked up somewhere else, at rest (setting a
        scene up, not a physical act): turned by ``yaw`` (rad) about the vertical,
        or by ``angles_deg`` [theta_x, theta_y, theta_z] as object_pose reports them
        (on its side, upside down)."""
        quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        if angles_deg is not None:
            from gen3.poses import rotation
            q = np.zeros(4)
            self.mj.mju_mat2Quat(q, rotation(angles_deg).flatten())
            quat = q.tolist()
        with self._lock:
            j = self.model.joint(name)
            self.data.qpos[j.qposadr[0]:j.qposadr[0] + 7] = [*map(float, pos), *quat]
            self.data.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0.0
            self.mj.mj_forward(self.model, self.data)

    def add_weld(self, name: str, first: str, second: str) -> None:
        """A weld between two objects, off until set_weld turns it on (a lid that
        clips onto its box)."""
        with self._lock:
            self._spec.add_equality(name=name, type=self.mj.mjtEq.mjEQ_WELD,
                                    objtype=self.mj.mjtObj.mjOBJ_BODY, name1=first,
                                    name2=second, active=False)
            self._recompile()
            self._welds = dict(getattr(self, "_welds", {}), **{name: (first, second)})

    def set_weld(self, name: str, on: bool) -> None:
        """Turn a weld on (the second object held where it is now, relative to the
        first) or off."""
        mj = self.mj
        with self._lock:
            k = self.model.equality(name).id
            if on:
                first, second = self._welds[name]
                mj.mj_forward(self.model, self.data)
                a, b = self.data.body(first), self.data.body(second)
                rel_pos = a.xmat.reshape(3, 3).T @ (b.xpos - a.xpos)
                rel = np.zeros(4)
                mj.mju_mulQuat(rel, np.array([a.xquat[0], -a.xquat[1], -a.xquat[2],
                                              -a.xquat[3]]), b.xquat)
                self.model.eq_data[k, 0:3] = 0.0
                self.model.eq_data[k, 3:6] = rel_pos
                self.model.eq_data[k, 6:10] = rel
                self.model.eq_data[k, 10] = 1.0
                # Kept: a rebuild of the model (an object added, connect()) starts
                # from the specification, where the weld holds nothing yet.
                self._weld_held = dict(getattr(self, "_weld_held", {}),
                                       **{name: self.model.eq_data[k].copy()})
            else:
                getattr(self, "_weld_held", {}).pop(name, None)
            self.data.eq_active[k] = 1 if on else 0

    def weld_on(self, name: str) -> bool:
        with self._lock:
            return bool(self.data.eq_active[self.model.equality(name).id])

    def remove(self, name: str) -> None:
        """Take an object away (the window, if open, keeps showing the old model)."""
        with self._lock:
            self._spec.delete(self._objects.pop(name))
            self._recompile()

    def _recompile(self):
        """A new model with the objects as they are now; the state carries over. A
        motion under way stops (its solutions were for the old model)."""
        self._halt()
        self.model, self.data = self._spec.recompile(self.model, self.data)
        self._index()
        self._generation += 1
        for name, held in getattr(self, "_weld_held", {}).items():   # set_weld's, again
            k = self.model.equality(name).id
            self.model.eq_data[k] = held
            self.data.eq_active[k] = 1

    def view(self):
        """Open MuJoCo's window on the simulation (it follows the physics). On
        macOS run the script with ``mjpython`` (from the mujoco package) instead of
        python. Add the objects first: the window shows the model as it is now."""
        import mujoco.viewer
        with self._lock:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        return self._viewer

    def objects(self) -> list:
        return list(self._objects)

    def object_pose(self, name: str) -> list:
        """Where an object really is: [x, y, z, theta_x, theta_y, theta_z] (m, deg)."""
        with self._lock:
            b = self.data.body(name)
            return [*b.xpos.tolist(), *angles(b.xmat.reshape(3, 3))]

    # ---- running --------------------------------------------------------------------
    def connect(self, read_only: bool = False) -> "SimArm":
        """Start the physics. ``read_only`` is taken as on the real arm and changes
        nothing here."""
        if not self._running:
            self._running = True
            if self.time_scale:
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
        return self

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        for stream in self._streams:
            stream.close()
        self._streams = []
        self._release_renderers()
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._cond:
            self._cond.notify_all()

    def _loop(self):
        wall0, sim0 = time.monotonic(), self.data.time
        while self._running:
            with self._cond:
                self._tick()
                self._cond.notify_all()
                t = self.data.time
            if self.time_scale:
                ahead = (t - sim0) / self.time_scale - (time.monotonic() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
            else:
                time.sleep(0)

    def _tick(self):
        d = self.data
        if self._twist is not None:
            self._twist_step()
        plan = self._plan
        if plan is not None and plan.result is None:
            t = d.time - plan.t0
            self._q_target = plan.at(t)
            behind = float(np.max(np.abs(d.qpos[self._arm_q] - self._q_target)))
            if t >= plan.duration:
                if behind < 0.0015 and float(np.max(np.abs(d.qvel[self._arm_v]))) < 0.05:
                    plan.result = "end"
                elif t > plan.duration + 2.0:
                    plan.result = "the arm did not settle at the target (blocked?)"
            elif behind > BEHIND:
                plan.result = "blocked: the joints fell behind their targets (a collision?)"
            if plan.result not in (None, "end"):
                self._q_target = d.qpos[self._arm_q].copy()
        d.ctrl[self._arm_u] = self._q_target
        self.mj.mj_step(self.model, d, nstep=SUBSTEPS)
        if self._viewer is not None and time.monotonic() - self._synced > 1 / 30:
            if self._viewer.is_running():
                self._viewer.sync()
            else:
                self._viewer = None
            self._synced = time.monotonic()

    def now(self) -> float:
        """Simulated time (s)."""
        return float(self.data.time)

    def sleep(self, seconds: float, cancel: Optional[threading.Event] = None) -> None:
        """Wait ``seconds`` of simulated time (Cancelled if ``cancel`` is set: the
        arm stops)."""
        self._wait_for(lambda: False, seconds, cancel)

    def _wait_for(self, done, timeout_s: float, cancel=None) -> bool:
        """Until done() (True) or ``timeout_s`` of simulated time (False). With no
        physics thread (time_scale None) the time is stepped here."""
        with self._cond:
            self._require_running()
            end = self.data.time + timeout_s - 1e-9
            while not done():
                if cancel is not None and cancel.is_set():
                    self._halt()
                    raise Cancelled()
                if self.data.time >= end:
                    return False
                if self._thread is None:
                    self._tick()
                else:
                    self._cond.wait(0.05)
                    self._require_running()
            return True

    def _require_running(self):
        if not self._running:
            raise RuntimeError("the simulation is not running: connect() it (or use `with`)")

    # ---- kinematics -------------------------------------------------------------------
    def _flange_now(self, data=None) -> np.ndarray:
        d = self.data if data is None else data
        m = np.eye(4)
        m[:3, :3] = d.site_xmat[self._site].reshape(3, 3)
        m[:3, 3] = d.site_xpos[self._site]
        return m

    def _ik(self, target: np.ndarray, seed: np.ndarray, scratch=None, iterations: int = 200):
        """Joint angles that put the flange at ``target`` (4x4), from ``seed``; None
        if none is found within the joint limits."""
        mj, m = self.mj, self.model
        d = scratch if scratch is not None else mj.MjData(m)
        q = np.array(seed, dtype=float)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        p_goal, r_goal = target[:3, 3], target[:3, :3]
        for _ in range(iterations):
            d.qpos[self._arm_q] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            r = d.site_xmat[self._site].reshape(3, 3)
            err = np.concatenate([p_goal - d.site_xpos[self._site], r @ _rot_log(r.T @ r_goal)])
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                return q
            mj.mj_jacSite(m, d, jacp, jacr, self._site)
            j = np.vstack([jacp[:, self._arm_v], jacr[:, self._arm_v]])
            dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), err)
            q = q + np.clip(dq, -0.3, 0.3)
            lo, hi = self._ranges[:, 0] + 1e-4, self._ranges[:, 1] - 1e-4
            q = np.where(self._limited, np.clip(q, lo, hi), q)
        return None

    def _joint_goal(self, degrees, current) -> Optional[np.ndarray]:
        """Degrees as the arm takes them (0..360) -> radians for the model: limited
        joints into (-180, 180], the others the nearest turn to where they are."""
        q = np.radians(np.asarray(degrees, dtype=float))
        out = np.empty_like(q)
        for k, (value, now) in enumerate(zip(q, current)):
            if self._limited[k]:
                value = (value + math.pi) % (2 * math.pi) - math.pi
                if not self._ranges[k, 0] - 1e-6 <= value <= self._ranges[k, 1] + 1e-6:
                    return None
            else:
                value = now + ((value - now + math.pi) % (2 * math.pi) - math.pi)
            out[k] = value
        return out

    def _touches_bench(self, q: np.ndarray, scratch) -> Optional[str]:
        """The arm's or the gripper's shape into the bench's (a desk, its edge, the
        plate, the floor) in posture ``q``: what touches what, or None. A real arm
        would crash there; the simulation would only push."""
        mj = self.mj
        scratch.qpos[:] = self.data.qpos
        scratch.qpos[self._arm_q] = q
        mj.mj_fwdPosition(self.model, scratch)
        for i in range(scratch.ncon):
            c = scratch.contact[i]
            if c.dist >= 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if a in self._bench and int(self.model.geom_bodyid[b]) in self._moving:
                    body = self.model.body(int(self.model.geom_bodyid[b])).name
                    return "%s into %s" % (body, self.model.geom(a).name or "the bench")
        return None

    def _zone_hit(self, flange: np.ndarray) -> Optional[str]:
        grip = flange[:3, 3] + flange[:3, :3] @ [0.0, 0.0, self.tcp_offset]
        for zone in self.zones:
            if zone["enabled"]:
                lo = np.asarray(zone["origin"]) - np.asarray(zone["dimensions"]) / 2
                hi = lo + np.asarray(zone["dimensions"])
                for p in (grip, flange[:3, 3]):
                    if np.all(p >= lo) and np.all(p <= hi):
                        return zone["name"]
        return None

    def _line(self, q0: np.ndarray, start: np.ndarray, goal: np.ndarray):
        """The flange from ``start`` to ``goal`` (4x4) in a straight line: (postures,
        duration), or (None, why)."""
        dp = goal[:3, 3] - start[:3, 3]
        dist = float(np.linalg.norm(dp))
        w = _rot_log(start[:3, :3].T @ goal[:3, :3])
        turn = math.degrees(float(np.linalg.norm(w)))
        n = max(1, math.ceil(dist / STEP_M), math.ceil(turn / STEP_DEG))
        scratch, qs, q = self.mj.MjData(self.model), [q0], q0
        for k in range(1, n + 1):
            s = k / n
            pose = np.eye(4)
            pose[:3, :3] = start[:3, :3] @ _rot_exp(w * s)
            pose[:3, 3] = start[:3, 3] + dp * s
            zone = self._zone_hit(pose)
            if zone is not None:
                return None, f"the path enters protection zone {zone!r}"
            nxt = self._ik(pose, q, scratch)
            if nxt is None:
                return None, "out of reach on the way (no posture puts the tool there)"
            if np.max(np.abs(nxt - q)) > MAX_JOINT_STEP:
                return None, "the path passes a singularity (the wrist would flip)"
            hit = self._touches_bench(nxt, scratch)
            if hit is not None:
                return None, f"the path touches the bench ({hit})"
            qs.append(nxt)
            q = nxt
        duration = 1.5 * max(dist / self.speed, turn / self.turn_speed_deg, 0.1)
        return qs, duration

    # ---- motion -------------------------------------------------------------------------
    def _execute(self, segments, cancel, timeout_s: Optional[float] = None) -> bool:
        timeout_s = self.move_timeout_s if timeout_s is None else timeout_s
        with self._cond:
            self._require_running()
            self._twist = None
            plan = _Plan(segments, self.data.time)
            self._plan = plan
            if not self._wait_for(lambda: plan.result is not None, timeout_s, cancel):
                self._halt()
                self.last_error = f"timed out after {timeout_s} s"
                return False
            if self._plan is plan:
                self._plan = None
        if plan.result == "end":
            return True
        self.last_error = "aborted: " + plan.result
        return False

    def _halt(self):
        """Stop where the arm is (lock held)."""
        if self._plan is not None and self._plan.result is None:
            self._plan.result = "stopped"
        self._plan, self._twist = None, None
        self._q_target = self.data.qpos[self._arm_q].copy()

    def stop(self) -> None:
        with self._cond:
            self._halt()

    def _start_state(self):
        with self._lock:
            return self.data.qpos[self._arm_q].copy(), self._flange_now()

    def reach(self, pose, cancel=None) -> bool:
        self.last_error = None
        q0, start = self._start_state()
        qs, how = self._line(q0, start, pose_matrix(flange_from_grip(pose, self.tcp_offset)))
        if qs is None:
            self.last_error = f"aborted: {how}"
            return False
        return self._execute([(qs, how)], cancel)

    def follow(self, poses, blend: float = 0.0, cancel=None) -> bool:
        """As the real arm's, but stopping at every pose: ``blend`` is not simulated."""
        self.last_error = None
        poses = list(poses)
        if not poses:
            return True
        q, start = self._start_state()
        segments = []
        for k, pose in enumerate(poses):
            goal = pose_matrix(flange_from_grip(pose, self.tcp_offset))
            qs, how = self._line(q, start, goal)
            if qs is None:
                self.last_error = f"invalid trajectory: waypoint {k}: {how}"
                return False
            segments.append((qs, how))
            q, start = qs[-1], goal
        return self._execute(segments, cancel, timeout_s=self.move_timeout_s * len(poses))

    def move_joints(self, degrees, cancel=None) -> bool:
        self.last_error = None
        q0, _ = self._start_state()
        goal = self._joint_goal(degrees, q0)
        if goal is None:
            self.last_error = "refused: a joint angle is outside its limits"
            return False
        # The way there, in joint space, kept off the bench: postures as finely
        # apart as a straight line is solved (STEP_DEG) checked in turn.
        scratch = self.mj.MjData(self.model)
        n = max(1, math.ceil(float(np.max(np.abs(goal - q0))) / math.radians(STEP_DEG)))
        for k in range(1, n + 1):
            hit = self._touches_bench(q0 + (goal - q0) * k / n, scratch)
            if hit is not None:
                self.last_error = f"refused: the way there touches the bench ({hit})"
                return False
        duration = 1.5 * math.degrees(float(np.max(np.abs(goal - q0)))) / self.joint_speed_deg
        return self._execute([([q0, goal], duration)], cancel)

    def home(self, cancel=None) -> bool:
        return self.move_joints(HOME_DEG, cancel)

    def rest(self, cancel=None) -> bool:
        return self.move_joints(joint_degrees(self.rest_posture), cancel)

    # ---- velocity -----------------------------------------------------------------------
    def send_twist(self, linear, angular=(0.0, 0.0, 0.0), frame: str = "base") -> bool:
        if frame not in ("base", "tool"):
            raise ValueError(f"frame must be 'base' or 'tool', not {frame!r}")
        self.last_error = None
        with self._cond:
            self._require_running()
            if self._plan is not None:
                self._halt()
            self._twist = (_capped(linear, self.speed),
                           np.radians(_capped(angular, self.turn_speed_deg)), frame)
            self._twist_pose = self._flange_now()
            self._twist_q = self.data.qpos[self._arm_q].copy()
            self._twist_scratch = self.mj.MjData(self.model)
            self._twist_error = None
        return True

    def _twist_step(self):
        linear, angular, frame = self._twist
        pose = self._twist_pose.copy()
        r = pose[:3, :3]
        if frame == "tool":
            linear, angular = r @ linear, r @ angular
        pose[:3, 3] += linear * CONTROL_DT
        pose[:3, :3] = _rot_exp(angular * CONTROL_DT) @ r
        why = None
        zone = self._zone_hit(pose)
        q = None if zone else self._ik(pose, self._twist_q, self._twist_scratch, iterations=30)
        if zone:
            why = f"the tool entered protection zone {zone!r}"
        elif q is None:
            why = "out of reach"
        elif np.max(np.abs(self.data.qpos[self._arm_q] - q)) > BEHIND:
            why = "blocked: the joints fell behind their targets (a collision?)"
        if why:
            self._twist_error = why
            self._halt()
            return
        self._twist_pose, self._twist_q, self._q_target = pose, q, q

    def move_until_contact(self, direction, force: float = 8.0, max_distance: float = 0.10,
                           speed: float = 0.02, cancel=None) -> bool:
        d = np.asarray(direction, dtype=float)
        if np.linalg.norm(d) == 0:
            raise ValueError("direction is zero")
        v = min(float(speed), float(self.speed))
        start_point, start_force = self.tool_point(), self.tool_force()
        self.send_twist(d / np.linalg.norm(d) * v)
        deadline = self.now() + 2 * max_distance / v + 2.0
        try:
            while True:
                self.sleep(CONTROL_DT, cancel)
                if np.linalg.norm(self.tool_force() - start_force) >= force:
                    return True
                if np.linalg.norm(self.tool_point() - start_point) >= max_distance:
                    self.last_error = f"no contact within {max_distance} m"
                    return False
                if self._twist is None:
                    self.last_error = f"aborted: {self._twist_error or 'stopped'}"
                    return False
                if self.now() > deadline:
                    self.last_error = "no contact before the time limit"
                    return False
        finally:
            self.stop()

    # ---- reachability -----------------------------------------------------------------
    def joints_for(self, pose) -> Optional[list]:
        q0, _ = self._start_state()
        target = pose_matrix(flange_from_grip(pose, self.tcp_offset))
        for seed in (q0, self._joint_goal(HOME_DEG, q0)):
            q = self._ik(target, seed)
            if q is not None:
                return [math.degrees(v) % 360.0 for v in q]
        self.last_error = "no inverse kinematics solution (sim)"
        return None

    # ---- gripper ------------------------------------------------------------------------
    def set_gripper(self, position: float, cancel=None) -> bool:
        self.last_error = None
        with self._lock:
            self._require_running()
            self.data.ctrl[self._grip_u] = 255.0 * min(max(float(position), 0.0), 1.0)
        start, last, still = self.now(), None, 0
        while self.now() - start < self.gripper_timeout_s:
            self.sleep(0.05, cancel)
            now = self.gripper_position()
            still = still + 1 if last is not None and abs(now - last) < 0.002 else 0
            last = now
            if still >= 5 and self.now() - start > 0.3:
                return True
        self.last_error = f"the fingers still moved after {self.gripper_timeout_s} s"
        return False

    def gripper_position(self) -> Optional[float]:
        with self._lock:
            return float(min(max(self.data.qpos[self._finger_q] / FINGER_CLOSED, 0.0), 1.0))

    def holding(self) -> bool:
        low, high = self.holding_range
        return low < self.gripper_position() < high

    # ---- state ----------------------------------------------------------------------------
    def status(self) -> dict:
        return {"arm_state": "ARMSTATE_SERVOING_READY", "servoing": "SINGLE_LEVEL_SERVOING",
                "firmware": "sim", "api": f"mujoco {self.mj.__version__}",
                "protection_zones": [{"name": z["name"], "enabled": z["enabled"],
                                      "shape": "RECTANGULAR_PRISM", "origin": list(z["origin"]),
                                      "dimensions": list(z["dimensions"])} for z in self.zones],
                "tool_pose": self.tool_pose(), "gripper": self.gripper_position()}

    def clear_faults(self) -> None:
        pass

    def tool_pose(self) -> list:
        with self._lock:
            f = self._flange_now()
        return grip_from_flange([*f[:3, 3].tolist(), *angles(f[:3, :3])], self.tcp_offset)

    def joint_positions(self) -> list:
        with self._lock:
            return [math.degrees(v) % 360.0 for v in self.data.qpos[self._arm_q]]

    def tool_force(self) -> np.ndarray:
        """The contact force on the hand (N, world frame), plus ``force_noise``:
        what the real arm estimates from its joint torques."""
        with self._lock:
            true = self._contact_force()
        return true + (self.rng.normal(0.0, self.force_noise, 3) if self.force_noise > 0 else 0.0)

    def _contact_force(self) -> np.ndarray:
        total, f6 = np.zeros(3), np.zeros(6)
        m, d = self.model, self.data
        for i in range(d.ncon):
            c = d.contact[i]
            on1 = m.geom_bodyid[c.geom1] in self._hand
            on2 = m.geom_bodyid[c.geom2] in self._hand
            if on1 == on2:
                continue
            self.mj.mj_contactForce(m, d, i, f6)
            force = c.frame.reshape(3, 3).T @ f6[:3]       # on geom2, world frame
            total += force if on2 else -force
        return total

    # ---- cameras ----------------------------------------------------------------------------
    def camera_intrinsics(self, sensor: str = "color") -> dict:
        if sensor not in CAMERAS:
            raise ValueError(f"sensor must be 'color' or 'depth', not {sensor!r}")
        if sensor == "color" and self.color_camera:
            c = self.color_camera
            return {"width": int(c["width"]), "height": int(c["height"]), "fx": float(c["fx"]),
                    "fy": float(c["fy"]), "cx": float(c["cx"]), "cy": float(c["cy"]),
                    "distortion": [0.0] * 5}
        w, h, f = CAMERAS[sensor]
        return {"width": w, "height": h, "fx": f, "fy": f, "cx": (w - 1) / 2, "cy": (h - 1) / 2,
                "distortion": [0.0] * 5}

    def camera_extrinsics(self) -> dict:
        """From the depth camera's frame to the colour camera's, as the mounts put them."""
        c, d = mount_matrix("color"), mount_matrix("depth")
        rel = np.linalg.inv(c) @ d
        return {"rotation": rel[:3, :3].tolist(), "translation": rel[:3, 3].tolist()}

    def camera_pose(self, sensor: str = "color") -> np.ndarray:
        with self._lock:
            return self._flange_now() @ mount_matrix(sensor)

    def render(self, sensor: str = "color") -> np.ndarray:
        """One picture now: colour RGB (H, W, 3) uint8, or depth uint16 millimetres
        (0: none) with the sensor's errors, as the real streams give them."""
        if sensor not in CAMERAS:
            raise ValueError(f"sensor must be 'color' or 'depth', not {sensor!r}")
        renderer = self._renderer(sensor)
        with self._lock:
            renderer.update_scene(self.data, camera=f"vision_{sensor}")
        image = renderer.render()
        if sensor == "color":
            return image.copy()
        depth = image.astype(float)
        depth[(depth < MIN_DEPTH) | (depth > FAR)] = np.nan
        if self._depth_errors is not None:
            depth = self._depth_errors.corrupt(depth)
            depth[depth < MIN_DEPTH] = np.nan
        raw = np.round(np.nan_to_num(depth, nan=0.0) * 1000.0)
        return np.clip(raw, 0, 65535).astype(np.uint16)

    def _release_renderers(self):
        """Close the renderers this thread made."""
        for r in (getattr(self._local, "renderers", None) or {}).values():
            r.close()
        self._local.renderers = None

    def _renderer(self, sensor: str):
        cache = getattr(self._local, "renderers", None)
        if cache is None or self._local.generation != self._generation:
            if cache:
                self._release_renderers()
            cache, self._local.generation = {}, self._generation
            self._local.renderers = cache
        if sensor not in cache:
            w, h, _ = CAMERAS[sensor]
            if sensor == "color" and self.color_camera:
                w, h = int(self.color_camera["width"]), int(self.color_camera["height"])
            r = self.mj.Renderer(self.model, height=h, width=w)
            if sensor == "depth":
                r.enable_depth_rendering()
            cache[sensor] = r
        return cache[sensor]

    def add_camera(self, name: str, pos: Sequence[float], target: Sequence[float],
                   fovy: float = 60.0) -> None:
        """A fixed camera in the scene (a webcam over the table), at ``pos`` looking
        at ``target``, the picture upright."""
        pos, target = np.asarray(pos, dtype=float), np.asarray(target, dtype=float)
        back = (pos - target) / np.linalg.norm(pos - target)       # MuJoCo cameras look along -z
        right = np.cross([0.0, 0.0, 1.0], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        quat = np.zeros(4)
        self.mj.mju_mat2Quat(quat, np.column_stack([right, up, back]).flatten())
        with self._lock:
            self._spec.worldbody.add_camera(name=name, pos=pos.tolist(), quat=quat.tolist(),
                                            fovy=float(fovy))
            self._recompile()

    def render_view(self, name: str, width: int = 1280, height: int = 720) -> np.ndarray:
        """One colour picture (RGB) from a fixed camera of the scene, rendered in the
        calling thread."""
        key = ("view", name, width, height)
        cache = getattr(self._local, "renderers", None)
        if cache is None or self._local.generation != self._generation:
            if cache:
                self._release_renderers()
            cache, self._local.generation = {}, self._generation
            self._local.renderers = cache
        if key not in cache:
            cache[key] = self.mj.Renderer(self.model, height=height, width=width)
        with self._lock:
            cache[key].update_scene(self.data, camera=name)
        return cache[key].render().copy()

    def view_camera(self, name: str) -> dict:
        """Where a fixed camera is and how it sees: {"pos", "rot" (camera to world,
        MuJoCo's: looking along -z, y up), "fovy" (deg)}."""
        with self._lock:
            c = self.data.camera(name)
            return {"pos": c.xpos.copy(), "rot": c.xmat.reshape(3, 3).copy(),
                    "fovy": float(self.model.camera(name).fovy[0])}

    def color_stream(self, hz: Optional[float] = None) -> _SimStream:
        stream = _SimStream(self, "color", hz or self.camera_hz)
        self._streams.append(stream)
        return stream

    def depth_stream(self, hz: Optional[float] = None) -> _SimStream:
        stream = _SimStream(self, "depth", hz or self.camera_hz)
        self._streams.append(stream)
        return stream


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def demo(view: bool = True, time_scale: Optional[float] = 1.0) -> bool:
    """A pick and place with the cube's true pose (no perception): what gen3's
    calls do on the simulated arm, end to end."""
    arm = SimArm(time_scale=time_scale)
    arm.add_box("cube", size=[0.04, 0.04, 0.04], pos=[0.50, 0.08], rgba=(0.85, 0.2, 0.2, 1))
    arm.add_box("tray", size=[0.14, 0.14, 0.01], pos=[0.38, -0.18], mass=1.0,
                rgba=(0.3, 0.3, 0.35, 1))
    if view:
        arm.view()
    with arm:
        x, y, z = arm.object_pose("cube")[:3]
        tx, ty, tz = arm.object_pose("tray")[:3]
        steps = [("open", lambda: arm.set_gripper(0.0)),
                 ("above the cube", lambda: arm.move_to([x, y, z + 0.10], 0.0)),
                 ("down", lambda: arm.move_to([x, y, z], 0.0)),
                 ("close", lambda: arm.set_gripper(1.0)),
                 ("holding", arm.holding),
                 ("lift", lambda: arm.move_to([x, y, z + 0.12], 0.0)),
                 ("above the tray", lambda: arm.move_to([tx, ty, z + 0.12], 0.0)),
                 ("down", lambda: arm.move_until_contact([0, 0, -1], force=5.0, max_distance=0.15)),
                 ("open", lambda: arm.set_gripper(0.0)),
                 ("up", lambda: arm.move_to([tx, ty, z + 0.12], 0.0)),
                 ("home", arm.home)]
        for name, step in steps:
            ok = step()
            print(f"  {name:15} {'ok' if ok else 'FAILED: ' + str(arm.last_error)}")
            if not ok:
                return False
        arm.sleep(0.5)
        cube = arm.object_pose("cube")
        on_tray = abs(cube[0] - tx) < 0.07 and abs(cube[1] - ty) < 0.07 and cube[2] > tz
        print(f"  the cube is {'on the tray' if on_tray else 'not on the tray'}: "
              f"[{cube[0]:.3f}, {cube[1]:.3f}, {cube[2]:.3f}]")
        if view:
            print("close the window to end")
            while arm._viewer is not None and arm._viewer.is_running():
                time.sleep(0.2)
        return on_tray


if __name__ == "__main__":
    import argparse
    import sys
    p = argparse.ArgumentParser(description="The simulated Gen3: a pick and place with the "
                                "cube's true pose. On macOS: mjpython -m gen3.sim")
    p.add_argument("--no-view", action="store_true", help="no window")
    p.add_argument("--fast", action="store_true", help="as fast as it runs, not real time")
    a = p.parse_args()
    sys.exit(0 if demo(view=not a.no_view, time_scale=None if a.fast else 1.0) else 1)
