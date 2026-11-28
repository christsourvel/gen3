"""gen3.ros.RosArm against ros2_kortex's fake hardware (mock_components) and MoveIt:
every Arm call the fake hardware can answer. Run by tests/ros/run.sh in the gen3-ros
image, which starts ros/arm.launch.py use_fake_hardware:=true first; skipped elsewhere.

Fake hardware follows every command exactly and has no twist interfaces, force
estimate, faults or camera: send_twist, move_until_contact, tool_force and
camera_intrinsics are checked for refusing cleanly, not for working."""
import os
import threading
import time

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("GEN3_ROS_FAKE"),
                                reason="needs ros/arm.launch.py with fake hardware (tests/ros/run.sh)")

from gen3 import Cancelled, make_arm  # noqa: E402
from gen3.poses import wrap_deg  # noqa: E402


@pytest.fixture(scope="module")
def arm():
    a = make_arm("ros", speed=0.10, joint_speed_deg=60.0, connect_timeout_s=30.0).connect()
    try:
        assert a.home(), a.last_error
        yield a
    finally:
        a.close()


def angles_close(a, b, tol=0.5):
    return all(abs(wrap_deg(x - y)) < tol for x, y in zip(a, b))


def pose_close(a, b, mm=2.0, deg=1.0):
    return (np.linalg.norm(np.subtract(a[:3], b[:3])) < mm / 1000
            and angles_close(a[3:], b[3:], deg))


def test_status_and_ready(arm):
    s = arm.status()
    assert s["arm_state"] == "ARMSTATE_SERVOING_LOW_LEVEL"
    assert s["servoing"] == "LOW_LEVEL_SERVOING"
    assert s["controllers"]["joint_trajectory_controller"] == "active"
    assert s["controllers"]["twist_controller"] == "inactive"
    assert s["firmware"] is None and s["protection_zones"] is None
    assert len(s["tool_pose"]) == 6
    assert arm.ready()


def test_home_is_kinovas_home(arm):
    assert arm.home(), arm.last_error
    assert angles_close(arm.joint_positions(), arm.home_deg)


def test_move_to_puts_the_grip_point_there_fingers_down(arm):
    assert arm.move_to([0.45, 0.05, 0.20], 0.3), arm.last_error
    assert pose_close(arm.tool_pose(), arm.grip_pose([0.45, 0.05, 0.20], 0.3))


def test_reach_runs_at_speed(arm):
    start = arm.tool_pose()
    target = [start[0], start[1] - 0.10, start[2], *start[3:]]
    t = time.monotonic()
    assert arm.reach(target), arm.last_error
    took = time.monotonic() - t
    assert pose_close(arm.tool_pose(), target)
    assert 0.9 < took < 4.0          # 0.10 m at 0.10 m/s, plus speeding up and slowing down


def test_follow_with_blend_ends_at_the_last_pose(arm):
    a = arm.grip_pose([0.40, 0.10, 0.25], 0.0)
    b = arm.grip_pose([0.50, 0.10, 0.25], 0.0)
    c = arm.grip_pose([0.50, -0.05, 0.25], 0.0)
    assert arm.follow([a, b, c], blend=0.03), arm.last_error
    assert pose_close(arm.tool_pose(), c)


def test_out_of_reach_is_refused_before_moving(arm):
    before = arm.joint_positions()
    assert arm.reach(arm.grip_pose([1.50, 0.0, 0.20], 0.0)) is False
    assert "refused" in arm.last_error
    assert arm.follow([arm.grip_pose([0.45, 0.0, 0.20], 0.0),
                       arm.grip_pose([1.50, 0.0, 0.20], 0.0)]) is False
    assert angles_close(arm.joint_positions(), before, 0.05)


def test_joints_for_and_reachable(arm):
    pose = arm.grip_pose([0.45, -0.10, 0.15], 0.5)
    joints = arm.joints_for(pose)
    assert joints is not None and len(joints) == 7
    assert arm.reachable(pose)
    assert not arm.reachable(arm.grip_pose([1.50, 0.0, 0.20], 0.0))
    assert "no inverse kinematics" in arm.last_error
    assert arm.move_joints(joints), arm.last_error
    assert pose_close(arm.tool_pose(), pose)


def test_move_joints_and_rest(arm):
    assert arm.move_joints([0.0] * 6) is False and "7 joints" in arm.last_error
    assert arm.rest(), arm.last_error
    assert arm.home(), arm.last_error


def test_cancel_stops_a_motion_and_raises(arm):
    assert arm.move_to([0.40, 0.15, 0.20], 0.0), arm.last_error
    target = arm.grip_pose([0.40, -0.15, 0.20], 0.0)
    cancel = threading.Event()
    threading.Timer(0.6, cancel.set).start()
    with pytest.raises(Cancelled):
        arm.reach(target, cancel)
    time.sleep(0.3)
    stopped_at = arm.tool_pose()
    time.sleep(0.3)
    assert pose_close(arm.tool_pose(), stopped_at, mm=0.5)      # holding, not drifting on
    assert not pose_close(stopped_at, target, mm=20)             # and short of the target


def test_stop_from_another_thread(arm):
    assert arm.move_to([0.40, 0.15, 0.20], 0.0), arm.last_error
    threading.Timer(0.6, arm.stop).start()
    assert arm.reach(arm.grip_pose([0.40, -0.15, 0.20], 0.0)) is False
    assert arm.last_error.startswith("aborted")
    assert arm.move_to([0.45, 0.0, 0.20], 0.0), arm.last_error      # and it moves again after


def test_gripper(arm):
    assert arm.set_gripper(1.0), arm.last_error
    closed = arm.gripper_position()
    assert closed > 0.8
    assert arm.set_gripper(0.0), arm.last_error
    assert arm.gripper_position() == pytest.approx(0.0, abs=0.02)
    assert not arm.holding()


def test_twist_is_refused_cleanly_without_twist_interfaces(arm):
    assert arm.send_twist([0.0, 0.0, 0.01]) is False
    assert "twist_controller" in arm.last_error
    assert arm.status()["controllers"]["joint_trajectory_controller"] == "active"
    assert arm.move_to([0.45, 0.0, 0.18], 0.0), arm.last_error     # still drives


def test_no_force_estimate_on_fake_hardware(arm):
    assert arm.move_until_contact([0, 0, -1]) is False
    assert "force" in arm.last_error
    with pytest.raises(RuntimeError, match="force"):
        arm.tool_force()


def test_camera_pose_and_no_camera_info(arm):
    m = arm.camera_pose("color")
    assert m.shape == (4, 4) and np.allclose(m[3], [0, 0, 0, 1])
    with pytest.raises(RuntimeError, match="CameraInfo"):
        arm.camera_intrinsics("color")


def test_clear_faults_without_a_fault_controller(arm):
    arm.clear_faults()
    assert "reset_fault" in arm.last_error


def test_through_the_socket_server(arm):
    from gen3.remote import RemoteArm
    from gen3.serve import ArmServer
    server = ArmServer(arm, "127.0.0.1", 0).start()
    try:
        with RemoteArm("127.0.0.1", server.server_address[1]) as remote:
            assert remote.move_to([0.45, 0.05, 0.20], 0.0) is True
            assert np.allclose(remote.tool_point(), [0.45, 0.05, 0.20], atol=0.002)
            assert remote.status()["servoing"] == "LOW_LEVEL_SERVOING"
    finally:
        server.shutdown()
