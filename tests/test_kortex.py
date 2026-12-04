"""KortexArm against the stand-in (gen3.testing): no arm, no kortex_api."""
import math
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
    # The turn: gen3's 30 deg/s, capped on connecting at the arm's own limit (the
    # stand-in's: the lab's Web App, 20 deg/s).
    assert t.angular_z == pytest.approx(20.0) and command.reference_frame == 2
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


def test_a_joint_move_carries_the_time_its_largest_turn_takes(rig):
    """A joint move is sent with a time (JOINT_CONSTRAINT_DURATION): the largest
    turn at joint_speed_deg. The arm refuses a speed over its own limit (the
    lab's arm, 2026-11-30: 30 deg/s against 25): within it, no stretching."""
    arm, fake = rig
    arm.joint_speed_deg = 12.0
    target = list(fake.joints)
    target[1] = (target[1] + 24.0) % 360.0                     # 24 deg on one joint
    assert arm.move_joints(target) is True
    constraint = fake.actions[-1].reach_joint_angles.constraint
    assert constraint.type == 1 and constraint.value == pytest.approx(24.0 / 12.0)


def test_a_joint_move_too_fast_for_the_arm_is_slowed_to_its_limit(rig):
    arm, fake = rig
    arm.joint_speed_deg = 50.0                                 # over the stand-in's 25
    target = list(fake.joints)
    target[1] = (target[1] + 50.0) % 360.0
    assert arm.move_joints(target) is True
    value = fake.actions[-1].reach_joint_angles.constraint.value
    assert 50.0 / value <= fake.joint_speed_limit + 1e-9 and value < 2 * 50.0 / 25.0


def test_a_joint_move_to_where_the_arm_is_is_not_sent(rig):
    arm, fake = rig
    assert arm.move_joints(list(fake.joints)) is True and fake.actions == []


def test_a_joint_past_its_limit_is_turned_back_to_it_first(rig):
    """Out of Kinova's retract posture (2026-12-01): joint 4 at -152.5 deg, past its
    limit of 147.82; the arm refuses every move it checks. Joint 4 alone is turned
    back to its limit by a reach move, then the move is made."""
    arm, fake = rig
    fake.joints = [0.07, 339.93, 179.65, 207.54, 0.18, 310.64, 89.91]
    start = [14.94, 325.68, 176.26, 276.67, 352.85, 258.29, 98.67]
    assert arm.move_joints(start) is True
    first = fake.actions[0].reach_joint_angles.joint_angles.joint_angles
    back = [first[i].value for i in range(7)]
    assert back[3] == pytest.approx(360.0 - 147.82)
    assert back[:3] + back[4:] == pytest.approx([0.07, 339.93, 179.65, 0.18, 310.64, 89.91])
    assert [round(v, 2) for v in fake.joints] == start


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


def test_a_tool_set_on_the_arm_is_allowed_for_reading_and_moving(rig):
    """The lab's arm had a tool of z = 0.2 m set in the Web App: it reports and
    takes that point's pose, not the flange's. gen3 reads the tool once on
    connecting and converts both ways."""
    from gen3.testing import standin
    from gen3.poses import TCP_OFFSET
    with standin() as fake:
        fake.tool = [0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
        fake.pose = [0.3, 0.0, 0.3, 180.0, 0.0, 90.0]     # the tool's point, fingers down
        from gen3.kortex import KortexArm
        arm = KortexArm('192.168.1.10', 'admin', 'admin').connect()
        assert arm.tool_transform == [0.0, 0.0, 0.2, 0.0, 0.0, 0.0]
        grip = arm.tool_pose()
        # The flange is 0.2 m above the tool's point (pointing down), the grip point
        # TCP_OFFSET below the flange.
        assert grip[2] == pytest.approx(0.3 + 0.2 - TCP_OFFSET, abs=1e-6)
        lower = list(grip)
        lower[2] -= 0.05
        assert arm.reach(lower) is True
        sent = fake.actions[-1].reach_pose.target_pose
        assert (sent.x, sent.y, sent.z) == pytest.approx((0.3, 0.0, 0.25), abs=1e-6)


def test_a_turn_of_more_than_a_quarter_is_made_in_two_halves(rig):
    """Near a half turn the arm's planner stalls (2026-11-30: 171 of 179 deg, and no
    end): a turn of more than a quarter goes halfway first."""
    arm, fake = rig
    start = list(fake.pose)
    assert arm.move_to([0.3, 0.0, 0.2], yaw=math.pi) is True    # a half turn of the hand
    assert len(fake.actions) == 2
    first = fake.actions[0].reach_pose.target_pose
    assert first.z == pytest.approx((start[2] + fake.pose[2]) / 2, abs=0.01)
    fake.actions.clear()
    assert arm.move_to([0.3, 0.0, 0.15], yaw=math.pi + 0.3) is True   # 17 deg: one move
    assert len(fake.actions) == 1
