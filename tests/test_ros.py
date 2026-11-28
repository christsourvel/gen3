"""gen3.ros without ROS: the pose, path and joint arithmetic RosArm does before it
talks to the robot side. The backend against ros2_kortex's fake hardware:
tests/ros/run.sh (in the gen3-ros image)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from gen3 import make_arm
from gen3.poses import rotation
from gen3.ros import (RosArm, blend_corners, intrinsics_from_camera_info, joint_move_duration,
                      joint_targets, matrix_from_quaternion, quaternion_from_matrix, turn_deg)


def test_make_arm_ros_builds_without_rclpy():
    arm = make_arm("ros", speed=0.05)
    assert isinstance(arm, RosArm) and arm.speed == 0.05 and arm.node is None
    arm.stop()                     # not connected: nothing to stop, no error
    with pytest.raises(RuntimeError, match="not connected"):
        arm.reach([0.4, 0.0, 0.2, 180.0, 0.0, 90.0])


@pytest.mark.parametrize("theta", [(180, 0, 90), (0, 0, 0), (10, -20, 30), (180, 0, -135),
                                   (90, 45, 0), (-170, 5, 179)])
def test_quaternions_round_trip_the_kortex_angles(theta):
    r = rotation(theta)
    q = quaternion_from_matrix(r)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert matrix_from_quaternion(q) == pytest.approx(r, abs=1e-12)


def test_turn_deg():
    assert turn_deg([0, 0, 0, 180, 0, 0], [0, 0, 0, 180, 0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert turn_deg([0, 0, 0, 180, 0, 0], [0, 0, 0, 180, 0, 90]) == pytest.approx(90.0)


def test_blend_rounds_each_inner_corner_within_the_blend():
    poses = [[0.0, 0.0, 0.2, 180, 0, 0], [0.1, 0.0, 0.2, 180, 0, 0], [0.1, 0.1, 0.2, 180, 0, 0]]
    assert blend_corners(poses, 0.0) == poses
    path = blend_corners(poses, 0.02)
    assert path[0] == poses[0] and path[-1] == poses[-1]
    corner = np.array(poses[1][:3])
    arc = np.array([p[:3] for p in path[1:-1]])
    assert len(arc) == 9
    assert np.linalg.norm(arc - corner, axis=1).max() == pytest.approx(0.02)
    assert np.linalg.norm(arc - corner, axis=1).min() > 0.005      # the corner itself is cut
    assert all(p[3:] == poses[1][3:] for p in path[1:-1])


def test_blend_never_takes_more_than_half_a_leg():
    poses = [[0, 0, 0, 0, 0, 0], [0.01, 0, 0, 0, 0, 0], [0.01, 0.2, 0, 0, 0, 0]]
    path = blend_corners(poses, 0.05)
    assert path[1][:3] == pytest.approx([0.005, 0.0, 0.0])


def test_joint_targets_take_continuous_joints_the_short_way():
    now = [3.0, 0.0, -3.0, 2.0]
    continuous = [True, False, True, False]
    # 190 deg: a continuous joint at 3.0 rad goes on to 3.316, not back to -2.967
    q = joint_targets([190, 230, 170, 350], now, continuous)
    assert q[0] == pytest.approx(math.radians(190))
    assert q[1] == pytest.approx(math.radians(-130))                  # limited: into [-pi, pi)
    assert q[2] == pytest.approx(math.radians(170) - 2 * math.pi)     # near -3.0
    assert q[3] == pytest.approx(math.radians(-10))


def test_joint_move_duration_caps_the_quintic_peak():
    assert joint_move_duration([0, 0], [1.0, 0.2], 1.0) == pytest.approx(1.875)
    assert joint_move_duration([0, 0], [0.0, 0.01], 1.0) == 0.5      # never shorter


def test_intrinsics_from_camera_info():
    info = SimpleNamespace(width=1280, height=720, d=[0.1, -0.2, 0.001, 0.002],
                           k=[900.0, 0, 640.5, 0, 901.0, 360.5, 0, 0, 1])
    assert intrinsics_from_camera_info(info) == {
        "width": 1280, "height": 720, "fx": 900.0, "fy": 901.0, "cx": 640.5, "cy": 360.5,
        "distortion": [0.1, -0.2, 0.001, 0.002, 0.0]}


def test_speed_factor_finds_the_fastest_stretch():
    from gen3.ros import speed_factor
    poses = [[0, 0, 0, 180, 0, 0], [0.01, 0, 0, 180, 0, 0], [0.05, 0, 0, 180, 0, 0],
             [0.05, 0, 0, 180, 0, 30]]
    times = [0.0, 0.1, 0.2, 0.3]
    # 0.04 m in 0.1 s = 0.4 m/s against 0.1 m/s; 30 deg in 0.1 s = 300 deg/s against 30
    assert speed_factor(poses, times, 0.1, 1000.0) == pytest.approx(4.0)
    assert speed_factor(poses, times, 0.1, 30.0) == pytest.approx(10.0)
    assert speed_factor(poses, times, 1.0, 1000.0) == 1.0
