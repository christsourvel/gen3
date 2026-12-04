import math
"""The simulated arm (gen3.sim): the interface behaves as on the real arm, the
cameras' geometry is exact, and a pick and place works. Skipped without MuJoCo."""
import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")

from gen3 import Cancelled, make_arm  # noqa: E402
from gen3.camera import deproject, depth_metres, project, to_frame  # noqa: E402
from gen3.sim import HOME_DEG  # noqa: E402


def same_angles(a, b, tol=0.05):
    return np.max(np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)) <= tol


@pytest.fixture
def sim():
    arm = make_arm("sim", time_scale=None, depth_noise=0.0, force_noise=0.0)
    arm.add_box("cube", size=[0.04, 0.04, 0.04], pos=[0.50, 0.05])
    with arm:
        yield arm


def test_starts_at_kinovas_home_with_the_tool_angles_the_arm_reports_there(sim):
    assert same_angles(sim.joint_positions(), HOME_DEG, 0.01)
    assert sim.tool_pose()[3:] == pytest.approx([90.0, 0.0, 90.0], abs=0.05)
    assert sim.ready() and sim.status()["firmware"] == "sim"


def test_a_move_ends_where_asked_and_an_unreachable_one_does_not_start(sim):
    assert sim.move_to([0.45, -0.10, 0.20], 0.3) is True and sim.last_error is None
    pose = sim.tool_pose()
    assert pose[:3] == pytest.approx([0.45, -0.10, 0.20], abs=1e-3)
    assert sim.move_to([1.3, 0.0, 0.2], 0.0) is False
    assert "out of reach" in sim.last_error
    assert sim.tool_pose()[:3] == pytest.approx(pose[:3], abs=1e-3)       # unmoved


def test_joint_moves_home_rest_and_limits(sim):
    assert sim.rest() is True
    assert sim.home() is True
    assert same_angles(sim.joint_positions(), HOME_DEG, 0.1)   # ends within 0.086 deg
    assert sim.move_joints([0, 170, 0, 0, 0, 0]) is False                  # joint 2 stops at 128 deg
    assert "limits" in sim.last_error


def test_the_fingers_close_along_the_flanges_x_across_the_yaw(sim):
    """kortex_description mounts the gripper on end_effector_link unrotated, its
    fingers on the link's x, as on the lab's arm (2026-11-24): move_to(yaw) closes
    them across yaw, along yaw - 90 deg."""
    for yaw, along in ((0.0, [0.0, 1.0, 0.0]), (math.pi / 2, [1.0, 0.0, 0.0])):
        assert sim.move_to([0.45, 0.0, 0.25], yaw)
        a, b = sim.data.body("gripper/right_pad").xpos, sim.data.body("gripper/left_pad").xpos
        across = (a - b) / np.linalg.norm(a - b)
        assert abs(across @ sim._flange_now()[:3, 0]) == pytest.approx(1.0, abs=1e-3)
        assert abs(across @ along) == pytest.approx(1.0, abs=1e-3)


def test_the_gripper_holds_what_is_between_the_fingers_and_not_nothing(sim):
    sim.move_to([0.30, -0.20, 0.10], 0.0)
    assert sim.set_gripper(1.0) is True and not sim.holding()
    assert sim.gripper_position() > 0.95
    sim.set_gripper(0.0)
    assert sim.gripper_position() < 0.02


def test_pick_and_place_with_the_true_pose(sim):
    x, y, z = sim.object_pose("cube")[:3]
    assert z == pytest.approx(0.02, abs=1e-3)
    assert sim.set_gripper(0.0)
    assert sim.move_to([x, y, 0.12], 0.0) and sim.move_to([x, y, z], 0.0)
    assert sim.set_gripper(1.0) and sim.holding()
    assert sim.move_to([x, y, 0.15], 0.0)
    assert sim.holding() and sim.object_pose("cube")[2] > 0.12
    assert sim.move_to([0.35, -0.15, 0.15], 0.0) and sim.move_to([0.35, -0.15, 0.025], 0.0)
    assert sim.set_gripper(0.0) and not sim.holding()
    assert sim.move_to([0.35, -0.15, 0.15], 0.0)
    sim.sleep(0.5)
    assert sim.object_pose("cube")[:3] == pytest.approx([0.35, -0.15, 0.02], abs=0.01)


def test_depth_seen_from_above_puts_the_table_and_the_cube_where_they_are(sim):
    sim.move_to([0.45, 0.0, 0.35], 0.0)
    k = sim.camera_intrinsics("depth")
    raw = sim.render("depth")
    assert raw.shape == (k["height"], k["width"]) and raw.dtype == np.uint16
    points = to_frame(deproject(depth_metres(raw), k), sim.camera_pose("depth"))
    z = points[..., 2]
    assert np.nanmedian(z) == pytest.approx(0.0, abs=1e-3)              # the table top
    # Above the grip point the camera sees the 2F-140's own fingers (as on the arm).
    cube = points[(z > 0.03) & (z < sim.tool_point()[2])]
    assert np.nanmax(cube[:, 2]) == pytest.approx(0.04, abs=2e-3)
    assert np.nanmean(cube[:, :2], axis=0) == pytest.approx([0.50, 0.05], abs=3e-3)


def test_the_colour_picture_shows_the_cube_where_project_says(sim):
    sim.move_to([0.45, 0.0, 0.35], 0.0)
    k = sim.camera_intrinsics("color")
    picture = sim.render("color")
    assert picture.shape == (k["height"], k["width"], 3)
    centre = np.linalg.inv(sim.camera_pose("color")) @ [0.50, 0.05, 0.04, 1.0]   # the top face
    u, v = np.round(project(centre[:3], k)).astype(int)
    r, g, b = picture[v, u].astype(int)
    assert r > g + 40 and r > b + 40                                        # red, not the wood


def test_the_depth_has_the_sensors_errors_unless_asked_not_to():
    with make_arm("sim", time_scale=None, depth_noise=1.0) as arm:
        arm.move_to([0.45, 0.0, 0.35], 0.0)
        raw = arm.render("depth")
        points = to_frame(deproject(depth_metres(raw), arm.camera_intrinsics("depth")),
                          arm.camera_pose("depth"))
    holes = float((raw == 0).mean())
    assert 0.005 < holes < 0.2
    assert np.nanmedian(points[..., 2]) == pytest.approx(0.0, abs=2e-3)
    assert np.nanstd(points[..., 2]) > 1e-4                                 # not perfect


def test_move_until_contact_finds_the_table(sim):
    sim.move_to([0.30, -0.20, 0.06], 0.0)
    assert sim.move_until_contact([0, 0, -1], force=8.0, max_distance=0.10) is True
    assert sim.tool_point()[2] < 0.012                                     # fingertips on the table
    assert sim._twist is None                                               # stopped


def test_move_until_contact_gives_up_after_max_distance(sim):
    sim.move_to([0.30, -0.20, 0.20], 0.0)
    assert sim.move_until_contact([0, 0, -1], max_distance=0.03, speed=0.05) is False
    assert sim.last_error == "no contact within 0.03 m"
    assert sim.tool_point()[2] == pytest.approx(0.17, abs=0.005)


def test_a_twist_moves_until_stopped(sim):
    sim.move_to([0.40, 0.0, 0.20], 0.0)
    start = sim.tool_point()
    assert sim.send_twist([0.0, 0.05, 0.0]) is True
    sim.sleep(1.0)
    sim.stop()
    moved = sim.tool_point() - start
    assert moved[1] == pytest.approx(0.05, abs=0.006) and abs(moved[0]) < 0.003
    sim.sleep(0.5)
    assert sim.tool_point()[1] == pytest.approx(start[1] + moved[1], abs=0.002)


def test_cancelling_from_another_thread_stops_the_arm(sim):
    sim.speed = 0.02
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    with pytest.raises(Cancelled):
        sim.move_to([0.30, -0.30, 0.10], 0.0, cancel=cancel)
    where = sim.tool_point()
    sim.sleep(0.5)
    assert sim.tool_point() == pytest.approx(where, abs=2e-3)


def test_a_motion_that_takes_too_long_times_out(sim):
    sim.speed, sim.move_timeout_s = 0.01, 2.0
    assert sim.move_to([0.30, -0.30, 0.10], 0.0) is False
    assert sim.last_error.startswith("timed out")


def test_follow_goes_through_the_poses_or_does_not_start(sim):
    poses = [sim.grip_pose(p, 0.0) for p in ([0.40, 0.0, 0.20], [0.45, 0.10, 0.20], [0.50, 0.0, 0.15])]
    assert sim.follow(poses) is True
    assert sim.tool_point() == pytest.approx([0.50, 0.0, 0.15], abs=1e-3)
    bad = poses[:1] + [sim.grip_pose([1.4, 0.0, 0.2], 0.0)]
    assert sim.follow(bad) is False
    assert sim.last_error.startswith("invalid trajectory: waypoint 1")
    assert sim.tool_point() == pytest.approx([0.50, 0.0, 0.15], abs=1e-3)


def test_reachability_without_moving(sim):
    before = sim.tool_point()
    assert len(sim.joints_for(sim.grip_pose([0.45, 0.1, 0.1], 0.5))) == 7
    assert sim.reachable(sim.grip_pose([1.4, 0.0, 0.1], 0.0)) is False
    assert sim.tool_point() == pytest.approx(before, abs=1e-6)


def test_a_protection_zone_refuses_a_path_through_it():
    zone = {"name": "wall", "origin": [0.45, 0.0, 0.15], "dimensions": [0.4, 0.02, 0.3]}
    with make_arm("sim", time_scale=None, zones=[zone]) as arm:
        assert arm.status()["protection_zones"][0]["name"] == "wall"
        assert arm.move_to([0.45, -0.15, 0.15], 0.0) is True
        assert arm.move_to([0.45, 0.15, 0.15], 0.0) is False
        assert "protection zone 'wall'" in arm.last_error


def test_streams_and_capture(sim, tmp_path):
    from gen3 import capture
    sim.move_to([0.45, 0.0, 0.35], 0.0)
    color, depth = sim.color_stream(hz=30), sim.depth_stream(hz=30)
    try:
        record = capture.capture(sim, str(tmp_path), 1, color, depth)
    finally:
        color.close()
        depth.close()
    saved = json.loads((tmp_path / "001.json").read_text())
    assert saved["tool_pose"][:3] == pytest.approx([0.45, 0.0, 0.35], abs=1e-3)
    assert record["depth_valid"] > 0.95
    cal = capture.calibration(sim)
    assert cal["intrinsics_depth"]["width"] == 480
    assert cal["extrinsics"]["translation"] == pytest.approx([-0.0275, -0.00961, 0.0], abs=1e-5)


def test_objects_come_and_go_while_it_runs(sim):
    sim.add_cylinder("can", radius=0.03, height=0.10, pos=[0.40, -0.20])
    sim.sleep(0.3)
    assert sim.object_pose("can")[:3] == pytest.approx([0.40, -0.20, 0.05], abs=2e-3)
    assert sim.move_to([0.40, 0.0, 0.2], 0.0)
    sim.remove("can")
    assert sim.objects() == ["cube"]


def test_the_real_arms_options_are_taken_so_scripts_switch_with_one_word():
    arm = make_arm("sim", ip="192.168.1.10", username="admin", password="admin",
                   connect_timeout_s=2.0, time_scale=None)
    assert arm.connect(read_only=True).ready()
    arm.close()


def test_real_time_runs_at_the_clocks_pace():
    with make_arm("sim", speed=0.10) as arm:                                # time_scale 1
        pose = arm.tool_pose()
        began = time.monotonic()
        assert arm.reach([pose[0] - 0.03, *pose[1:]]) is True              # 3 cm back from Home
        assert time.monotonic() - began > 0.25
        start = arm.now()
        time.sleep(0.3)
        assert arm.now() - start == pytest.approx(0.3, abs=0.15)


def test_a_bench_scene_and_a_real_camera_lens_replace_the_defaults():
    """A particular bench (the lab's two desks) instead of the default table, and a
    real colour camera's calibration, its optical centre off the picture's middle."""
    from gen3.sim import SimArm
    lens = {"width": 1280, "height": 720, "fx": 1297.67, "fy": 1298.63, "cx": 620.91, "cy": 238.28}
    scene = [{"name": "desk", "type": "box", "size": [0.23, 0.37, 0.015],
              "pos": [0.48, 0.0, 0.006], "rgba": [0.7, 0.7, 0.7, 1], "floor_z": -0.74}]
    arm = SimArm(time_scale=None, scene=scene, color_camera=lens, light="even")
    names = [arm.model.geom(i).name for i in range(arm.model.ngeom)]
    assert "desk" in names and "table" not in names
    assert arm.camera_intrinsics("color") == dict(lens, distortion=[0.0] * 5)
    assert arm.render("color").shape == (720, 1280, 3)
    arm.close()


def test_a_weld_holds_where_it_was_turned_on_even_after_a_rebuild():
    from gen3.sim import SimArm
    arm = SimArm(time_scale=None)
    arm.add_box("box", size=[0.10, 0.06, 0.02], pos=[0.45, 0.0])
    arm.add_box("lid", size=[0.10, 0.06, 0.005], pos=[0.30, 0.20])
    arm.add_weld("snap", "box", "lid")
    arm.place_object("lid", [0.45, 0.0, 0.0225])
    arm.set_weld("snap", True)
    arm.add_box("other", size=[0.02, 0.02, 0.02], pos=[0.6, 0.3])     # rebuilds the model
    arm.connect()
    arm.sleep(0.5)
    box, lid = arm.object_pose("box"), arm.object_pose("lid")
    assert arm.weld_on("snap")
    assert abs(lid[0] - box[0]) < 0.002 and abs(lid[1] - box[1]) < 0.002
    arm.close()
