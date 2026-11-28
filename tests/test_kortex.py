"""KortexArm against the stand-in (gen3.testing): no arm, no kortex_api."""
import threading
import time

import pytest

from gen3 import Cancelled, make_arm
from gen3.poses import TCP_OFFSET
from gen3.testing import standin


@pytest.fixture
def rig():
    with standin() as fake:
        arm = make_arm("kortex", ip="10.0.0.5", speed=0.05, move_timeout_s=1.0).connect()
        yield arm, fake
        arm.close()


def test_connects_to_the_given_address_in_single_level_servoing(rig):
    arm, fake = rig
    assert fake.address == ("10.0.0.5", 10000) and fake.servoing == 2   # SINGLE_LEVEL_SERVOING in the real enum
    assert fake.session.username == "admin"


def test_a_move_is_one_reach_pose_to_the_flange_at_the_set_speed(rig):
    arm, fake = rig
    assert arm.move_to([0.45, 0.0, 0.10], yaw=0.0) is True
    action, = fake.actions
    pose = action.reach_pose.target_pose
    assert (pose.x, pose.y, pose.z) == pytest.approx((0.45, 0.0, 0.10 + TCP_OFFSET))
    assert (pose.theta_x, pose.theta_y, pose.theta_z) == pytest.approx((180.0, 0.0, -90.0))
    assert action.reach_pose.constraint.speed.translation == pytest.approx(0.05)


def test_the_reported_tool_pose_is_the_grip_point(rig):
    arm, fake = rig
    arm.move_to([0.45, 0.1, 0.10], yaw=0.5)
    assert arm.tool_point() == pytest.approx([0.45, 0.1, 0.10])


def test_a_base_offset_moves_everything_into_the_callers_frame():
    with standin() as fake:
        arm = make_arm("kortex", base=(0.0, 0.0, 0.75)).connect()
        arm.move_to([0.45, 0.0, 0.85], yaw=0.0)
        assert fake.actions[0].reach_pose.target_pose.z == pytest.approx(0.10 + TCP_OFFSET)
        assert arm.tool_point() == pytest.approx([0.45, 0.0, 0.85])


def test_an_aborted_move_returns_false(rig):
    arm, fake = rig
    fake.abort_next = True
    assert arm.move_to([0.4, 0.0, 0.2], 0.0) is False
    assert arm.last_error == "aborted: CONTROL_JOINT_POSITION_LIMIT"
    assert arm.move_to([0.4, 0.0, 0.2], 0.0) is True and arm.last_error is None


def test_a_refused_command_returns_false_with_the_reason(rig):
    """The arm raises KServerException when it will not take a request (in fault,
    wrong servoing mode, a bad target): the contract is False, not an exception."""
    arm, fake = rig
    for command in (lambda: arm.move_to([0.4, 0.0, 0.2], 0.0), lambda: arm.move_joints([0] * 7),
                    arm.home, lambda: arm.set_gripper(1.0)):
        fake.refuse_next = True
        assert command() is False
        assert arm.last_error.startswith("refused:") and "METHOD_FAILED" in arm.last_error
    assert fake.callbacks == {}          # no notification subscription left behind


def test_a_move_that_never_ends_times_out_and_stops_the_arm(rig):
    arm, fake = rig
    fake.hang = True
    assert arm.move_to([0.4, 0.0, 0.2], 0.0) is False
    assert fake.stops == 1 and arm.last_error.startswith("timed out")


def test_cancelling_stops_the_arm_mid_move(rig):
    arm, fake = rig
    fake.move_s = 5.0
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    began = time.monotonic()
    with pytest.raises(Cancelled):
        arm.move_to([0.4, 0.0, 0.2], 0.0, cancel)
    assert time.monotonic() - began < 1.0 and fake.stops == 1
    assert not fake.callbacks   # unsubscribed


def test_joint_moves_and_home(rig):
    arm, fake = rig
    assert arm.rest() is True
    joints = fake.actions[0].reach_joint_angles.joint_angles.joint_angles
    assert len(joints) == 7 and joints[1].value == pytest.approx(360 - 20.0, abs=0.01)
    assert arm.home() is True
    assert fake.actions[1].handle == "home-handle"


def test_closing_on_nothing_is_not_holding(rig):
    arm, fake = rig
    assert arm.set_gripper(1.0) is True
    assert arm.gripper_position() == pytest.approx(1.0) and not arm.holding()


def test_closing_on_something_is_holding_and_open_is_not(rig):
    arm, fake = rig
    fake.object_at = 0.55
    assert not arm.holding()                  # open: not holding (the thesis's check said it was)
    arm.set_gripper(1.0)
    assert arm.gripper_position() == pytest.approx(0.55) and arm.holding()
    fake.drop()
    time.sleep(0.01)
    for _ in range(10):
        arm.gripper_position()
    assert not arm.holding()


def test_cancelling_a_gripper_wait(rig):
    arm, fake = rig
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        arm.set_gripper(1.0, cancel)


def test_the_context_manager_stops_and_disconnects():
    with standin() as fake:
        with make_arm("kortex").connect():
            pass
        assert fake.stops == 1 and not fake.connected and fake.session is None


def test_unknown_backend():
    with pytest.raises(ValueError):
        make_arm("nope")
    with pytest.raises(NotImplementedError):
        make_arm("ros")


def test_an_unreachable_arm_is_a_clear_connection_error():
    with standin() as fake:
        fake.unreachable = True
        with pytest.raises(ConnectionError, match="cannot reach the Gen3 at 192.168.1.10"):
            make_arm("kortex").connect()


def test_kortex_api_3_is_refused_with_the_reason():
    import sys
    with standin():
        sys.modules["kortex_api.TCPTransport"] = None   # 3.x ships no TCP transport
        with pytest.raises(ImportError, match="Kortex API 3.x.*Link arms"):
            make_arm("kortex").connect()


def test_status_reports_state_mode_firmware_and_pose_without_moving(rig):
    arm, fake = rig
    s = arm.status()
    assert s["arm_state"] == "ARMSTATE_SERVOING_READY" and s["servoing"] == "SINGLE_LEVEL_SERVOING"
    assert s["firmware"] == "2.8.0" and len(s["tool_pose"]) == 6 and s["gripper"] is not None
    assert arm.ready() and not fake.actions


def test_a_faulted_arm_is_not_ready_until_cleared(rig):
    arm, fake = rig
    fake.arm_state = "ARMSTATE_IN_FAULT"
    assert not arm.ready()
    arm.clear_faults()
    assert arm.ready()


def test_a_read_only_session_leaves_the_servoing_mode_alone():
    with standin() as fake:
        fake.servoing = 3                      # someone else holds low-level servoing
        arm = make_arm("kortex").connect(read_only=True)
        assert fake.servoing == 3 and len(arm.joint_positions()) == 7


def test_joint_positions_follow_joint_moves(rig):
    arm, fake = rig
    arm.move_joints([10, 20, 30, 40, 50, 60, 70])
    assert arm.joint_positions() == pytest.approx([10, 20, 30, 40, 50, 60, 70])


# ---- reachability (Kinova's 111-kinematics) -----------------------------------
def test_reachable_asks_the_arms_inverse_kinematics_for_the_flange_pose(rig):
    arm, fake = rig
    pose = arm.grip_pose([0.45, 0.0, 0.10], 0.0)
    joints = arm.joints_for(pose)
    assert joints is not None and len(joints) == 7 and arm.reachable(pose)
    asked = fake.ik_requests[-1]
    assert asked.cartesian_pose.z == pytest.approx(0.10 + TCP_OFFSET)
    assert [asked.guess.joint_angles[i].value for i in range(7)] == fake.joints
    assert fake.actions == []                       # nothing moved


def test_an_unreachable_pose_is_false_with_the_reason(rig):
    arm, fake = rig
    assert arm.reachable(arm.grip_pose([1.5, 0.0, 0.10], 0.0)) is False
    assert arm.last_error.startswith("no inverse kinematics solution")
    assert fake.actions == []


# ---- trajectories (Kinova's 110-Waypoints) ---------------------------------------
def test_follow_sends_one_trajectory_of_flange_poses_blending_only_between(rig):
    arm, fake = rig
    points = [[0.40, 0.0, 0.20], [0.45, 0.0, 0.10], [0.45, 0.10, 0.20]]
    assert arm.follow([arm.grip_pose(p, 0.0) for p in points], blend=0.02) is True
    trajectory, = fake.actions
    waypoints = [trajectory.waypoints[k].cartesian_waypoint for k in range(3)]
    assert [w.pose.z for w in waypoints] == pytest.approx([p[2] + TCP_OFFSET for p in points])
    assert [w.blending_radius for w in waypoints] == [0.0, 0.02, 0.0]
    assert {w.maximum_linear_velocity for w in waypoints} == {0.05}
    assert {w.reference_frame for w in waypoints} == {3}            # base frame
    assert arm.tool_point() == pytest.approx(points[-1], abs=1e-6)


def test_a_trajectory_out_of_reach_is_refused_before_moving(rig):
    arm, fake = rig
    poses = [arm.grip_pose(p, 0.0) for p in ([0.4, 0.0, 0.2], [1.5, 0.0, 0.2])]
    assert arm.follow(poses) is False
    assert fake.actions == []
    assert arm.last_error == "invalid trajectory: waypoint 1: TRAJECTORY_ERROR_TYPE_OUTSIDE_WORKSPACE"


def test_cancelling_a_trajectory_stops_the_arm(rig):
    arm, fake = rig
    fake.hang = True
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    with pytest.raises(Cancelled):
        arm.follow([arm.grip_pose([0.4, 0.0, 0.2], 0.0)] * 2, cancel=cancel)
    assert fake.stops == 1


# ---- velocity (Kinova's 102/03 twist command) ---------------------------------------
def test_a_twist_is_capped_at_the_arms_speeds(rig):
    arm, fake = rig
    assert arm.send_twist([0.3, 0.4, 0.0], [0.0, 0.0, 90.0], frame="tool") is True
    command = fake.twists[-1]
    t = command.twist
    assert (t.linear_x, t.linear_y) == pytest.approx((0.03, 0.04))        # 0.05 m/s, same way
    assert t.angular_z == pytest.approx(30.0) and command.reference_frame == 2
    fake.refuse_next = True
    assert arm.send_twist([0.0, 0.0, -0.01]) is False and "refused" in arm.last_error
    with pytest.raises(ValueError):
        arm.send_twist([0.0, 0.0, 0.01], frame="world")


def test_move_until_contact_stops_on_the_force(rig):
    arm, fake = rig
    fake.contact_z = fake.pose[2] - 0.01
    assert arm.move_until_contact([0, 0, -1], force=8.0, speed=0.05) is True
    assert fake.twist is None and fake.stops >= 1
    assert fake.pose[2] == pytest.approx(fake.contact_z)


def test_move_until_contact_gives_up_after_max_distance(rig):
    arm, fake = rig
    z0 = fake.pose[2]
    assert arm.move_until_contact([0, 0, -1], max_distance=0.01, speed=0.05) is False
    assert arm.last_error == "no contact within 0.01 m"
    assert fake.twist is None and z0 - fake.pose[2] == pytest.approx(0.01, abs=0.003)


def test_cancelling_a_contact_move_stops_the_arm(rig):
    arm, fake = rig
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    with pytest.raises(Cancelled):
        arm.move_until_contact([0, 0, -1], max_distance=0.5, speed=0.05, cancel=cancel)
    assert fake.twist is None and fake.stops == 1


# ---- protection zones (Kinova's 100/02) and the vision module (500/01) -----------------
def test_status_lists_the_protection_zones(rig):
    from gen3.testing import Msg
    arm, fake = rig
    assert arm.status()["protection_zones"] == []
    fake.zones = [Msg(name="table", is_enabled=True,
                      shape=Msg(shape_type=3, origin=Msg(x=0.5, y=0.0, z=-0.05),
                                dimensions=[1.0, 1.0, 0.1]))]
    assert arm.status()["protection_zones"] == [
        {"name": "table", "enabled": True, "shape": "RECTANGULAR_PRISM",
         "origin": [0.5, 0.0, -0.05], "dimensions": [1.0, 1.0, 0.1]}]


def test_camera_intrinsics_from_the_vision_module(rig):
    from gen3.camera import camera_matrix
    arm, fake = rig
    intrinsics = arm.camera_intrinsics()
    assert (intrinsics["width"], intrinsics["height"]) == (1280, 720)
    assert (intrinsics["fx"], intrinsics["cx"]) == (653.7, 642.1)
    assert intrinsics["distortion"] == [0.07, -0.16, 0.001, 0.002, 0.11]
    assert fake.intrinsics_asked == (1, 3)                     # colour, the vision device
    k, dist = camera_matrix(intrinsics, width=640)             # a stream at half size
    assert k[0, 0] == pytest.approx(653.7 / 2) and k[1, 2] == pytest.approx(360.9 / 2)
    assert dist.shape == (5,)
    arm.camera_intrinsics("depth")
    assert fake.intrinsics_asked[0] == 2
    fake.vision = False
    with pytest.raises(RuntimeError):
        arm.camera_intrinsics()


def test_a_joint_move_carries_the_joint_speed_limit(rig):
    arm, fake = rig
    arm.joint_speed_deg = 12.0
    assert arm.move_joints([0.0, 344.0, 180.0, 214.0, 0.0, 310.0, 90.0]) is True
    constraint = fake.actions[-1].reach_joint_angles.constraint
    assert constraint.type == 2 and constraint.value == pytest.approx(12.0)   # JOINT_CONSTRAINT_SPEED
    arm.rest()
    assert fake.actions[-1].reach_joint_angles.constraint.value == pytest.approx(12.0)


def test_an_arm_is_never_sent_a_posture_for_another_number_of_joints(rig):
    arm, fake = rig
    fake.joints = [0.0, 344.0, 75.0, 0.0, 300.0, 0.0]           # an arm with 6 joints
    assert arm.move_joints([0.0] * 7) is False
    assert "7 joint angles for an arm with 6" in arm.last_error and fake.actions == []
    assert arm.rest() is True                     # its rest posture does not fit: its own Home
    assert fake.actions[-1].handle == "home-handle"
    assert arm.move_joints([0.0] * 6) is True


def test_joint_targets_are_sent_as_the_arm_reports_them(rig):
    arm, fake = rig
    assert arm.move_joints([363.0, -52.3, 0.0, 0.0, 300.0, 0.0, 0.0]) is True
    sent = [j.value for j in fake.actions[-1].reach_joint_angles.joint_angles.joint_angles]
    assert sent[0] == pytest.approx(3.0) and sent[1] == pytest.approx(307.7)
