"""KortexArm with Kinova's real message classes and the stand-in's client: the
fields gen3 sets exist and take its values. Skipped without kortex_api."""
import pytest

pb = pytest.importorskip("kortex_api.autogen.messages.Base_pb2")

from gen3.kortex import KortexArm  # noqa: E402
from gen3.poses import TCP_OFFSET  # noqa: E402
from gen3.testing import FakeArm  # noqa: E402


@pytest.fixture
def rig():
    arm = KortexArm(speed=0.07, move_timeout_s=1.0)
    fake = FakeArm(end=pb.ACTION_END, abort=pb.ACTION_ABORT)
    arm.base_client = arm.cyclic = arm.device_manager = arm.vision_config = fake
    fake.Refused = refused
    return arm, fake


def refused(message):
    """A real KServerException, as the arm sends when it refuses a request."""
    from kortex_api.Exceptions.KServerException import KServerException
    from kortex_api.autogen.messages import Frame_pb2
    frame, error = Frame_pb2.Frame(), Frame_pb2.Error()
    error.error_code, error.error_sub_code, error.error_sub_string = 1, 1, message
    frame.payload = error.SerializeToString()
    return KServerException(frame)


def test_reach_pose_with_real_messages(rig):
    arm, fake = rig
    assert arm.move_to([0.45, 0.0, 0.10], yaw=0.0) is True
    action, = fake.actions
    assert isinstance(action, pb.Action) and action.HasField("reach_pose")
    pose = action.reach_pose.target_pose
    assert (pose.x, pose.z, pose.theta_x, pose.theta_z) == pytest.approx((0.45, 0.10 + TCP_OFFSET, 180.0, -90.0))
    assert action.reach_pose.constraint.speed.translation == pytest.approx(0.07)
    assert arm.tool_point() == pytest.approx([0.45, 0.0, 0.10], abs=1e-5)


def test_abort_with_real_event_values(rig):
    arm, fake = rig
    fake.abort_next = True
    assert arm.move_to([0.45, 0.0, 0.10], yaw=0.0) is False
    assert arm.last_error == "aborted: CONTROL_JOINT_POSITION_LIMIT"


def test_a_real_kserverexception_is_a_refusal(rig):
    """kortex.py catches the real KException, of which KServerException is one."""
    arm, fake = rig
    fake.refuse_next = True
    assert arm.move_to([0.45, 0.0, 0.10], yaw=0.0) is False
    assert "METHOD_FAILED" in arm.last_error


def test_joints_home_and_gripper_with_real_messages(rig):
    arm, fake = rig
    assert arm.rest() is True
    assert len(fake.actions[0].reach_joint_angles.joint_angles.joint_angles) == 7   # the 7-DOF arm
    assert arm.home() is True
    fake.object_at = 0.5
    assert arm.set_gripper(1.0) and arm.holding()


def test_the_real_transport_gives_up_on_a_silent_address_quickly():
    """10.255.255.1 is not routed: without the timeout this waits 75 s or more."""
    import time
    began = time.monotonic()
    with pytest.raises(ConnectionError):
        KortexArm(ip="10.255.255.1", connect_timeout_s=0.5).connect()
    assert time.monotonic() - began < 3.0


def test_the_enums_status_names_exist_in_the_real_api():
    from kortex_api.autogen.messages import Common_pb2
    assert Common_pb2.ArmState.Name(Common_pb2.ARMSTATE_SERVOING_READY) == "ARMSTATE_SERVOING_READY"
    assert pb.ServoingMode.Name(pb.SINGLE_LEVEL_SERVOING) == "SINGLE_LEVEL_SERVOING"
    assert hasattr(pb.FirmwareBundleVersions(), "main_bundle_version")


def test_the_stand_in_uses_the_real_enum_values():
    from kortex_api.autogen.messages import Common_pb2
    from gen3 import testing
    assert testing.ARM_STATES == {n: Common_pb2.ArmState.Value(n) for n in Common_pb2.ArmState.keys()}
    assert testing.SERVOING_MODES == {n: pb.ServoingMode.Value(n) for n in pb.ServoingMode.keys()}
    for name in ("ACTION_END", "ACTION_ABORT", "GRIPPER_POSITION", "REACH_JOINT_ANGLES"):
        assert getattr(testing, name) == getattr(pb, name), name
    assert testing.SUB_ERRORS == {n: pb.SubErrorCodes.Value(n) for n in testing.SUB_ERRORS}
    assert testing.TRAJECTORY_ERRORS == {n: pb.TrajectoryErrorType.Value(n)
                                         for n in testing.TRAJECTORY_ERRORS}
    assert testing.FRAMES == {n: pb.CartesianReferenceFrame.Value(n) for n in testing.FRAMES}
    assert testing.SHAPES == {n: pb.ShapeType.Value(n) for n in pb.ShapeType.keys()}
    from kortex_api.autogen.messages import DeviceConfig_pb2, VisionConfig_pb2
    assert testing.VISION == DeviceConfig_pb2.VISION
    assert testing.RESOLUTIONS == {n: VisionConfig_pb2.Resolution.Value(n)
                                   for n in VisionConfig_pb2.Resolution.keys()}
    assert testing.SENSORS == {n: VisionConfig_pb2.Sensor.Value(n)
                               for n in VisionConfig_pb2.Sensor.keys()}
    assert hasattr(pb.ActionNotification(), "abort_details")


def test_inverse_kinematics_with_real_messages(rig):
    arm, fake = rig
    pose = arm.grip_pose([0.45, 0.0, 0.10], 0.0)
    assert len(arm.joints_for(pose)) == 7     # the 7-DOF arm
    data = fake.ik_requests[-1]
    assert isinstance(data, pb.IKData)
    assert data.cartesian_pose.z == pytest.approx(0.10 + TCP_OFFSET)
    assert arm.reachable(arm.grip_pose([1.5, 0.0, 0.10], 0.0)) is False
    assert "no solution" in arm.last_error


def test_waypoint_trajectory_with_real_messages(rig):
    arm, fake = rig
    poses = [arm.grip_pose(p, 0.0) for p in ([0.4, 0.0, 0.2], [0.45, 0.0, 0.1], [0.45, 0.1, 0.2])]
    assert arm.follow(poses, blend=0.02) is True
    trajectory, = fake.actions
    assert isinstance(trajectory, pb.WaypointList) and len(trajectory.waypoints) == 3
    middle = trajectory.waypoints[1]
    assert middle.HasField("cartesian_waypoint")
    assert middle.cartesian_waypoint.reference_frame == pb.CARTESIAN_REFERENCE_FRAME_BASE
    assert middle.cartesian_waypoint.blending_radius == pytest.approx(0.02)
    assert middle.cartesian_waypoint.maximum_linear_velocity == pytest.approx(0.07)
    assert arm.follow([poses[0], arm.grip_pose([1.5, 0.0, 0.2], 0.0)]) is False
    assert arm.last_error.endswith("waypoint 1: TRAJECTORY_ERROR_TYPE_OUTSIDE_WORKSPACE")


def test_twist_and_contact_with_real_messages(rig):
    arm, fake = rig
    assert arm.send_twist([0.0, 0.0, -0.02], frame="tool") is True
    command = fake.twists[-1]
    assert isinstance(command, pb.TwistCommand)
    assert command.reference_frame == pb.CARTESIAN_REFERENCE_FRAME_TOOL
    assert command.twist.linear_z == pytest.approx(-0.02)
    arm.stop()
    fake.contact_z = fake.pose[2] - 0.005
    assert arm.move_until_contact([0, 0, -1], speed=0.05) is True


def test_protection_zones_and_intrinsics_with_real_enums(rig):
    from gen3.testing import Msg
    arm, fake = rig
    fake.zones = [Msg(name="wall", is_enabled=False,
                      shape=Msg(shape_type=pb.CYLINDER, origin=Msg(x=0.0, y=0.6, z=0.3),
                                dimensions=[0.1, 0.6]))]
    zone, = arm.status()["protection_zones"]
    assert zone["shape"] == "CYLINDER" and zone["enabled"] is False
    intrinsics = arm.camera_intrinsics()
    assert (intrinsics["width"], intrinsics["height"]) == (1280, 720)
    from kortex_api.autogen.messages import VisionConfig_pb2
    assert fake.intrinsics_asked[0] == VisionConfig_pb2.SENSOR_COLOR


def test_the_calls_gen3_makes_exist_on_the_real_clients():
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
    from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient
    for name in ("ComputeInverseKinematics", "ValidateWaypointList", "ExecuteWaypointTrajectory",
                 "SendTwistCommand", "ReadAllProtectionZones", "ExecuteAction",
                 "ExecuteActionFromReference", "SendGripperCommand", "Stop"):
        assert callable(getattr(BaseClient, name)), name
    assert callable(DeviceManagerClient.ReadAllDevices)
    assert callable(VisionConfigClient.GetIntrinsicParameters)


def test_extrinsics_with_the_real_message_fields(rig):
    from kortex_api.autogen.messages import VisionConfig_pb2
    from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient
    e = VisionConfig_pb2.ExtrinsicParameters()
    e.rotation.row3.column3, e.translation.t_x = 1.0, -0.02   # the fields kortex.py reads
    assert callable(VisionConfigClient.GetExtrinsicParameters)
    arm, fake = rig
    assert arm.camera_extrinsics()["translation"][0] == -0.0275
