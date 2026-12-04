"""The Gen3 vision module: its colour and depth streams, where its cameras are, and
pixels <-> points.

Streams (RTSP, from the arm's address; no Kortex session needed):
    colour  rtsp://<ip>/color, H.264, read with OpenCV (opencv-python-headless)
    depth   rtsp://<ip>/depth, 16-bit millimetres in GStreamer's own RTP payload
            (rtpgstdepay), which OpenCV and ffmpeg cannot read: read through
            ``gst-launch-1.0`` (GStreamer with its "good" plugins: apt
            gstreamer1.0-tools gstreamer1.0-plugins-good, or brew gstreamer),
            the pipeline Kinova's own driver uses (ros2_kortex_vision).

Calibration comes from the arm: ``arm.camera_intrinsics(sensor)`` (Kortex
session); camera_matrix() makes OpenCV's matrices of it.

Where the cameras are: fixed on the flange (CAMERA_MOUNTS, from
kortex_description), so ``arm.camera_pose(sensor)`` is the flange's pose times
the mount. A camera frame is an optical one: z along the view, x to the right of
the picture, y down. deproject() makes a depth picture into points in that frame;
to_frame() moves them into the base frame; project() is the way back to pixels.

The depth camera (an Intel RealSense D410: stereo, no projector of its own) sees
nothing nearer than about 0.18 m, and little on plain, untextured surfaces.
"""

import math
import os
import shutil
import subprocess
import threading
import time
from typing import Optional, Sequence, Tuple

import numpy as np

from gen3.poses import rotation

# Each camera's frame on the flange (kortex_description's end_effector_link, the
# frame the arm reports with no tool set): position (m) and URDF roll-pitch-yaw
# (rad), from kortex_description arms/gen3/{6,7}dof/urdf/gen3_macro.xacro
# (camera_color_frame, camera_depth_frame). rpy (pi, pi, 0) is a half turn about
# the flange's z: the cameras look along it, as the fingers point. The depth
# camera's offset from the colour one differs between that file (27.5 mm, 9.6 mm)
# and Kinova's vision driver (19.5 mm, 5 mm); the arm's own calibration
# (arm.camera_extrinsics()) is to be compared with both on the arm.
# The vision module sits as kortex_description puts it: checked on the lab's arm
# (2026-11-24) by measuring one object from two hand positions 5 cm apart. With
# these mounts the two agree within 2 mm; turned 90 deg either way, or 180, they
# differ by 7-10 cm. (The gripper is turned a quarter turn from kortex_description,
# the camera is not: gen3.sim.GRIPPER_TURN_DEG.)
CAMERA_TURN_DEG = 0.0
CAMERA_MOUNTS = {
    "color": ((0.0, 0.05639, -0.00305), (math.pi, math.pi, 0.0)),
    "depth": ((0.0275, 0.066, -0.00305), (math.pi, math.pi, 0.0)),
}
DEPTH_SCALE = 0.001          # m per unit of the depth stream (millimetres)
MIN_DEPTH = 0.18             # m: the D410 sees nothing nearer


# ---- geometry -------------------------------------------------------------------
def pose_matrix(pose: Sequence[float]) -> np.ndarray:
    """4x4 of a Kortex pose [x, y, z, theta_x, theta_y, theta_z] (m, deg)."""
    m = np.eye(4)
    m[:3, :3] = rotation(pose[3:6])
    m[:3, 3] = pose[:3]
    return m


def mount_matrix(sensor: str = "color") -> np.ndarray:
    """4x4 of a camera's frame in the flange's (CAMERA_MOUNTS)."""
    if sensor not in CAMERA_MOUNTS:
        raise ValueError(f"sensor must be one of {sorted(CAMERA_MOUNTS)}, not {sensor!r}")
    xyz, (roll, pitch, yaw) = CAMERA_MOUNTS[sensor]
    m = np.eye(4)
    m[:3, :3] = rotation([math.degrees(roll), math.degrees(pitch), math.degrees(yaw)])
    m[:3, 3] = xyz
    turn = np.eye(4)
    turn[:3, :3] = rotation([0.0, 0.0, CAMERA_TURN_DEG])
    return turn @ m


def to_frame(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Points (..., 3) through a 4x4 (e.g. camera frame -> base: arm.camera_pose())."""
    points = np.asarray(points, dtype=float)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def camera_matrix(intrinsics: dict, width: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """OpenCV's camera matrix K (3x3) and distortion vector (k1, k2, p1, p2, k3)
    from ``arm.camera_intrinsics()``. ``width``: the picture's width if it is not
    the calibrated one (the stream scaled), to scale K to it; the aspect ratio must
    match, as it does for the vision module's resolutions of one sensor."""
    scale = 1.0 if width is None or not intrinsics.get("width") else width / intrinsics["width"]
    k = np.array([[intrinsics["fx"] * scale, 0.0, intrinsics["cx"] * scale],
                  [0.0, intrinsics["fy"] * scale, intrinsics["cy"] * scale],
                  [0.0, 0.0, 1.0]])
    return k, np.asarray(intrinsics["distortion"], dtype=float)


def _distort(x, y, d):
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)


def project(points: np.ndarray, intrinsics: dict) -> np.ndarray:
    """Points (..., 3) in a camera's frame -> pixels (..., 2) [u, v], with the
    lens's distortion (OpenCV's model). Points behind the camera give NaN."""
    p = np.asarray(points, dtype=float)
    z = np.where(p[..., 2] > 0, p[..., 2], np.nan)
    x, y = p[..., 0] / z, p[..., 1] / z
    d = intrinsics["distortion"]
    if any(d):
        x, y = _distort(x, y, d)
    return np.stack([intrinsics["fx"] * x + intrinsics["cx"],
                     intrinsics["fy"] * y + intrinsics["cy"]], axis=-1)


def deproject(depth_m: np.ndarray, intrinsics: dict, pixels: Optional[np.ndarray] = None) -> np.ndarray:
    """Depth (m; NaN or 0 where there is none) -> points (..., 3) in the camera's
    frame. The whole picture (H, W) -> (H, W, 3), or only ``pixels`` (..., 2) with
    ``depth_m`` their depths. The lens's distortion is undone (a few fixed-point
    steps); the depth camera's is usually zero."""
    depth = np.asarray(depth_m, dtype=float)
    if pixels is None:
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    else:
        pixels = np.asarray(pixels, dtype=float)
        u, v = pixels[..., 0], pixels[..., 1]
    x0 = (u - intrinsics["cx"]) / intrinsics["fx"]
    y0 = (v - intrinsics["cy"]) / intrinsics["fy"]
    x, y = x0, y0
    d = intrinsics["distortion"]
    if any(d):
        for _ in range(8):
            xd, yd = _distort(x, y, d)
            x, y = x - (xd - x0), y - (yd - y0)
    z = np.where(depth > 0, depth, np.nan)
    return np.stack([x * z, y * z, z], axis=-1)


def depth_metres(raw: np.ndarray) -> np.ndarray:
    """The depth stream's 16-bit millimetres -> metres, NaN where it has none."""
    m = raw.astype(np.float32) * DEPTH_SCALE
    m[raw == 0] = np.nan
    return m


# ---- streams --------------------------------------------------------------------
class _Latest:
    """The newest frame of a stream read in a thread, with when it arrived."""

    def __init__(self):
        self._frame, self._at = None, 0.0
        self._cond = threading.Condition()
        self.alive = True
        self.error: Optional[str] = None

    def _put(self, frame):
        with self._cond:
            self._frame, self._at = frame, time.monotonic()
            self._cond.notify_all()

    def latest(self) -> Tuple[Optional[np.ndarray], float]:
        """(frame or None, time.monotonic() it arrived)."""
        with self._cond:
            return self._frame, self._at

    def wait_newer(self, than: float, timeout: float = 5.0) -> Optional[np.ndarray]:
        """The first frame that arrives after ``than`` (time.monotonic()), or None."""
        end = time.monotonic() + timeout
        with self._cond:
            while self._at <= than:
                left = end - time.monotonic()
                if left <= 0 or not self.alive:
                    return None
                self._cond.wait(left)
            return self._frame

    def close(self):
        self.alive = False
        with self._cond:
            self._cond.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def settled(stream, timeout_s: float = 30.0):
    """A colour frame once the picture has settled after a move: frames from now
    on until one is no sharper than the sharpest before it (its edges: the
    variance of the Laplacian); the sharpest. The first frame after the arm
    stops is blurred (2026-12-01, the real arm: sharpness 3 and 9 against 63-77
    a moment later; a model then found no tiger head in a sharp-looking box)."""
    import time as _time
    import cv2
    best, best_sharp = None, -1.0
    while True:
        frame = stream.wait_newer(_time.monotonic(), timeout_s)
        if frame is None:
            return best
        sharp = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        if sharp <= best_sharp:
            return best
        best, best_sharp = frame, sharp


class ColorStream(_Latest):
    """The colour stream, read in a thread: latest() is RGB (H, W, 3). Over TCP
    (``tcp``), which gets through Docker's NAT; reconnects if the stream drops."""

    def __init__(self, ip: str = "192.168.1.10", tcp: bool = True):
        super().__init__()
        import cv2
        self.cv2, self.url = cv2, f"rtsp://{ip}/color"
        if tcp:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def close(self):
        """Stop reading and wait for the reader to release the stream: released,
        it tells the camera the session is over. Left to die with the program it
        does not, and the camera refuses new sessions for a while (RTSP 503)."""
        super().close()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)

    def _read(self):
        cv2 = self.cv2
        while self.alive:
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            while self.alive and capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                self._put(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            capture.release()
            if self.alive:
                self.error = f"no colour stream from {self.url}; retrying"
                time.sleep(2.0)


def depth_pipeline(ip: str, width: int, height: int, tcp: bool = True) -> list:
    """The gst-launch-1.0 command for the depth stream: Kinova's pipeline
    (rtspsrc, rtpgstdepay), raw GRAY16_LE frames of exactly width x height to
    stdout. A stream of another size does not negotiate, and gst-launch says so,
    rather than giving frames cut wrong."""
    # -e: on an interrupt gst-launch ends the stream (EOS), and rtspsrc tells the
    # camera the session is over; killed outright it does not, and the camera then
    # refuses the next session for a while ("Could not write to resource").
    return ["gst-launch-1.0", "-q", "-e", "rtspsrc", f"location=rtsp://{ip}/depth", "latency=30",
            *(["protocols=tcp"] if tcp else []), "!", "rtpgstdepay", "!",
            f"video/x-raw,format=GRAY16_LE,width={width},height={height}", "!",
            "fdsink", "fd=1", "sync=false"]


def _why(stderr: str, width: int, height: int) -> str:
    """gst-launch's first error, with what it means when it is a known one."""
    lines = [l.strip() for l in stderr.splitlines() if l.strip()]
    first = next((l for l in lines if l.startswith("ERROR")), lines[-1] if lines else "")
    if "not-negotiated" in stderr or "not negotiated" in stderr:
        return (f"the depth stream is not {width}x{height} 16-bit: give DepthStream the size "
                f"arm.camera_intrinsics('depth') reports ({first})")
    if "Could not connect" in stderr or "Could not open resource" in stderr:
        return f"cannot reach the depth stream ({first})"
    return "the depth stream ended" + (f": {first}" if first else "")


class DepthStream(_Latest):
    """The depth stream, read in a thread: latest() is uint16 (H, W), millimetres,
    0 where there is no depth (depth_metres() makes metres of it). ``width``,
    ``height``: the depth camera's resolution, as ``arm.camera_intrinsics("depth")``
    gives it (480 x 270 by default). Reconnects if the stream drops; why it is not
    coming is in ``error``. ``command`` replaces the gst-launch-1.0 command (tests)."""

    def __init__(self, ip: str = "192.168.1.10", width: int = 480, height: int = 270,
                 tcp: bool = True, command: Optional[list] = None):
        super().__init__()
        self.width, self.height = int(width), int(height)
        self.command = command or depth_pipeline(ip, self.width, self.height, tcp)
        if command is None and shutil.which("gst-launch-1.0") is None:
            raise RuntimeError(
                "the depth stream needs GStreamer: gst-launch-1.0 is not installed (apt "
                "gstreamer1.0-tools gstreamer1.0-plugins-good; brew install gstreamer; "
                "or the gen3-kortex image)")
        self._process = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        size = self.width * self.height * 2
        while self.alive:
            process = subprocess.Popen(self.command, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, bufsize=0)
            self._process = process
            buffer = bytearray()
            while self.alive:
                chunk = process.stdout.read(size - len(buffer))
                if not chunk:
                    break
                buffer += chunk
                if len(buffer) == size:
                    frame = np.frombuffer(bytes(buffer), dtype="<u2")
                    self._put(frame.reshape(self.height, self.width).copy())
                    buffer.clear()
            process.kill()
            err = process.stderr.read().decode(errors="replace").strip()
            process.wait()
            if self.alive:
                self.error = _why(err, self.width, self.height) + "; retrying"
                time.sleep(2.0)

    def close(self):
        super().close()
        process = self._process
        if process is not None and process.poll() is None:
            import signal
            process.send_signal(signal.SIGINT)        # end the session properly
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()


class VisionModule:

    def __init__(self, ip: str = "192.168.1.10"):
        self.ip = ip

    def color(self, flush: int = 5) -> Optional[np.ndarray]:
        """One RGB picture, or None. Opens the stream, skips ``flush`` frames the
        stream had buffered, and closes it again: slow (about a second) but always
        current. ColorStream keeps it open instead, for video."""
        import cv2
        capture = cv2.VideoCapture(f"rtsp://{self.ip}/color")
        try:
            frame = None
            for _ in range(flush):
                ok, grabbed = capture.read()
                frame = grabbed if ok else frame
            return None if frame is None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()

    def depth(self, width: int = 480, height: int = 270, timeout: float = 5.0) -> Optional[np.ndarray]:
        """One depth picture (uint16 millimetres), or None: opens the stream, takes
        the third frame (the first may be from before), closes it. DepthStream
        keeps it open instead."""
        with DepthStream(self.ip, width, height) as stream:
            t = time.monotonic()
            for _ in range(3):
                frame = stream.wait_newer(t, timeout)
                if frame is None:
                    return None
                t = stream.latest()[1]
            return frame
