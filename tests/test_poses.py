import math

import numpy as np
import pytest

from gen3.poses import (TCP_OFFSET, angles, fingers_down, flange_from_grip, grip_from_flange,
                        joint_degrees, rotation)


def test_fingers_down_points_the_tool_z_down():
    for yaw in (0.0, 0.7, -2.0):
        assert rotation(fingers_down(yaw)) @ [0, 0, 1] == pytest.approx([0, 0, -1])


def test_fingers_down_closes_across_yaw():
    # fingers close along the flange's y: with yaw 0 that is the base's x axis
    # (the thesis's convention: yaw is the direction across which they close)
    for yaw in (0.0, math.pi / 4, -1.0):
        closing = rotation(fingers_down(yaw)) @ [0, 1, 0]
        assert abs(closing @ [math.cos(yaw), math.sin(yaw), 0]) == pytest.approx(1.0)


def test_fingers_down_flange_sits_straight_above_the_grip_point():
    grip = [0.45, -0.1, 0.05, *fingers_down(0.3)]
    flange = flange_from_grip(grip)
    assert flange[:3] == pytest.approx([0.45, -0.1, 0.05 + TCP_OFFSET])
    assert flange[3:] == grip[3:]


def test_grip_and_flange_round_trip_in_any_orientation():
    for theta in ([90, 0, 90], [180, 30, -45], [10, -20, 170]):
        grip = [0.4, 0.2, 0.1, *theta]
        assert grip_from_flange(flange_from_grip(grip)) == pytest.approx(grip)


def test_a_zero_tcp_offset_changes_nothing():
    pose = [0.4, 0.2, 0.1, 90, 0, 90]
    assert flange_from_grip(pose, 0.0) == pytest.approx(pose)


def test_joint_angles_go_as_the_arm_takes_them():
    assert joint_degrees([0.0, -math.pi / 2, 2 * math.pi + 0.1]) == \
        pytest.approx([0.0, 270.0, math.degrees(0.1)])


def test_rotation_is_proper():
    r = rotation([33, -12, 140])
    assert np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)


def test_angles_are_rotations_inverse():
    rng = np.random.default_rng(1)
    for theta in [*rng.uniform(-170, 170, (20, 3)).tolist(), [180.0, 0.0, -90.0], [10.0, 90.0, 20.0]]:
        assert rotation(angles(rotation(theta))) == pytest.approx(rotation(theta), abs=1e-9)
