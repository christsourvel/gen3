"""The vision module's geometry and streams (gen3.camera), and the capture tool,
against the stand-in: no arm, no GStreamer."""
import json
import os
import sys
import time

import numpy as np
import pytest

from gen3.camera import (CAMERA_MOUNTS, CAMERA_TURN_DEG, DepthStream, deproject, depth_metres, mount_matrix,
                         pose_matrix, project, to_frame)
from gen3.poses import TCP_OFFSET, flange_from_grip, rotation
from gen3.testing import standin

DEPTH = {"width": 480, "height": 270, "fx": 360.0, "fy": 360.0, "cx": 243.9, "cy": 137.9,
         "distortion": [0.0] * 5}
COLOR = {"width": 1280, "height": 720, "fx": 653.7, "fy": 651.6, "cx": 642.1, "cy": 360.9,
         "distortion": [0.07, -0.16, 0.001, 0.002, 0.11]}


def test_the_cameras_look_along_the_flanges_z_as_the_fingers_point():
    """kortex_description's mounts (on the lab's arm the camera is not turned,
    CAMERA_TURN_DEG; the gripper is)."""
    assert CAMERA_TURN_DEG == 0.0
    turn = rotation([0.0, 0.0, CAMERA_TURN_DEG])
    for sensor in CAMERA_MOUNTS:
        m = mount_matrix(sensor)
        assert m[:3, :3] == pytest.approx(turn @ np.diag([-1.0, -1.0, 1.0]), abs=1e-9)
        assert m[:3, 2] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)   # along the fingers
    assert mount_matrix("depth")[:3, 3] - mount_matrix("color")[:3, 3] == pytest.approx(
        turn @ [0.0275, 0.00961, 0.0], abs=1e-5)


def test_pixels_and_points_round_trip_with_distortion():
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(-0.2, 0.2, 50), rng.uniform(-0.1, 0.1, 50),
                              rng.uniform(0.25, 0.8, 50)])
    for intrinsics in (DEPTH, COLOR):
        pixels = project(points, intrinsics)
        back = deproject(points[:, 2], intrinsics, pixels=pixels)
        assert back == pytest.approx(points, abs=1e-6)


def test_a_flat_table_seen_from_above_comes_out_flat_in_the_base_frame():
    """Fingers down, the grip point 0.30 m above a table at z = 0: every depth pixel
    is the camera's height, and the points land on z = 0 under the camera."""
    grip = [0.45, 0.05, 0.30, 180.0, 0.0, 30.0]
    camera = pose_matrix(flange_from_grip(grip, TCP_OFFSET)) @ mount_matrix("depth")
    height = camera[2, 3]
    assert height == pytest.approx(0.30 + TCP_OFFSET + 0.00305, abs=1e-6)
    depth = np.full((270, 480), height)
    world = to_frame(deproject(depth, DEPTH), camera)
    assert world[..., 2] == pytest.approx(0.0, abs=1e-9)
    centre = to_frame(deproject(np.array(height), DEPTH, pixels=np.array([DEPTH["cx"], DEPTH["cy"]])),
                      camera)
    assert centre[:2] == pytest.approx(camera[:2, 3], abs=1e-9)


def test_no_depth_is_nan():
    raw = np.array([[0, 1234], [65535, 180]], dtype=np.uint16)
    m = depth_metres(raw)
    assert np.isnan(m[0, 0]) and m[0, 1] == pytest.approx(1.234) and m[1, 1] == pytest.approx(0.18)
    assert np.isnan(deproject(m, DEPTH)[0, 0]).all()


# ---- the depth stream, with a stand-in for gst-launch-1.0 -------------------------
FAKE_GST = r"""
import sys, time
import numpy as np
w, h, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out = sys.stdout.buffer
for k in range(n):
    frame = (np.arange(w * h, dtype="<u2") + k).reshape(h, w)
    data = frame.tobytes()
    for i in range(0, len(data), 997):        # in pieces that do not line up with frames
        out.write(data[i:i + 997]); out.flush()
    time.sleep(0.02)
sys.stderr.write("ERROR: pipeline stopped (the fake's end)")
"""


def test_the_depth_stream_cuts_the_bytes_into_frames():
    w, h = 64, 36
    with DepthStream(width=w, height=h,
                     command=[sys.executable, "-c", FAKE_GST, str(w), str(h), "4"]) as stream:
        deadline = time.monotonic() + 5
        while stream.error is None and time.monotonic() < deadline:
            time.sleep(0.02)
        frame, _ = stream.latest()
    assert frame.dtype == np.uint16 and frame.shape == (h, w)
    assert frame[0, 0] == 3 and frame[1, 0] == w + 3          # the last of 4 frames, rows in order
    assert "the fake's end" in stream.error


def test_waiting_for_a_newer_depth_frame():
    w, h = 16, 9
    with DepthStream(width=w, height=h,
                     command=[sys.executable, "-c", FAKE_GST, str(w), str(h), "50"]) as stream:
        first = stream.wait_newer(0.0, timeout=5)
        t = stream.latest()[1]
        later = stream.wait_newer(t, timeout=5)
    assert first is not None and later is not None and later[0, 0] > first[0, 0]


def test_without_gstreamer_the_depth_stream_says_what_to_install(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="GStreamer"):
        DepthStream()


# ---- the arm's side: extrinsics, camera pose -----------------------------------------
def test_camera_extrinsics_and_pose_from_the_arm():
    with standin() as fake:
        from gen3 import make_arm
        arm = make_arm("kortex", base=(0.0, 0.0, 0.75)).connect(read_only=True)
        e = arm.camera_extrinsics()
        assert e["translation"] == [-0.0275, -0.0096, 0.0] and e["rotation"][2][2] == 1.0
        assert fake.extrinsics_asked == 3
        pose = arm.camera_pose("color")
        flange = pose_matrix(fake.pose)
        expected = flange[:3, 3] + flange[:3, :3] @ mount_matrix("color")[:3, 3] + [0, 0, 0.75]
        assert pose[:3, 3] == pytest.approx(expected)
        assert pose[:3, 2] == pytest.approx(flange[:3, 2])          # looks along the flange's z
        arm.close()


# ---- the capture tool ------------------------------------------------------------------
class FakeStream:
    def __init__(self, frame):
        self.frame, self.error = frame, None

    def wait_newer(self, than, timeout=5.0):
        return self.frame


def test_capture_saves_pictures_poses_and_calibration(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from gen3 import capture
    from gen3 import make_arm
    color = np.zeros((72, 128, 3), np.uint8)
    color[:, :, 0] = 200                                            # red, in RGB
    depth = np.arange(48 * 27, dtype=np.uint16).reshape(27, 48) * 40
    with standin() as fake:
        arm = make_arm("kortex").connect(read_only=True)
        cal = capture.calibration(arm)
        assert cal["intrinsics_depth"]["width"] == 1280 and cal["extrinsics"]["translation"][0] == -0.0275
        record = capture.capture(arm, str(tmp_path), 7, FakeStream(color), FakeStream(depth))
        arm.close()
    assert fake.actions == [] and fake.twists == []                   # nothing commanded
    saved = json.loads((tmp_path / "007.json").read_text())
    assert saved["tool_pose"] == pytest.approx(record["tool_pose"])
    assert np.asarray(saved["camera_pose"]["depth"]).shape == (4, 4)
    back = cv2.imread(str(tmp_path / "007_depth.png"), cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint16 and (back == depth).all()
    picture = cv2.imread(str(tmp_path / "007_color.png"))
    assert picture[0, 0, 2] == 200                                   # still red (BGR on disk)
    assert saved["depth_valid"] == pytest.approx(1 - 1 / depth.size)


def test_capture_refuses_while_the_arm_moves(tmp_path):
    pytest.importorskip("cv2")
    from gen3 import capture
    from gen3 import make_arm
    with standin() as fake:
        arm = make_arm("kortex").connect(read_only=True)
        original = fake.RefreshFeedback

        def moving():
            fake.joints = [q + 1.0 for q in fake.joints]
            return original()
        fake.RefreshFeedback = moving
        original_wait = capture.wait_still
        try:
            capture.wait_still = lambda arm, **kw: original_wait(arm, timeout_s=0.4)
            with pytest.raises(RuntimeError, match="did not stop"):
                capture.capture(arm, str(tmp_path), 1, FakeStream(np.zeros((4, 4, 3), np.uint8)))
        finally:
            capture.wait_still = original_wait
        arm.close()
    assert not os.listdir(tmp_path)
