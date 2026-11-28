"""Finding the object in the depth picture (gen3.place.locate): a made-up depth
picture of a block on a table, seen from above, and the model's box round it."""
import math

import numpy as np
import pytest

from gen3.camera import project, to_frame
from gen3.place import Found, grip_height, locate

K = {"width": 480, "height": 270, "fx": 330.0, "fy": 330.0, "cx": 240.0, "cy": 135.0,
     "distortion": [0.0] * 5}


def looking_down(x, y, height, turn_deg=0.0):
    """Camera 4x4 in the base frame: at (x, y, height), looking straight down."""
    t = math.radians(turn_deg)
    rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = rz @ np.diag([1.0, -1.0, -1.0])     # optical z down, x along the base's x
    m[:3, 3] = [x, y, height]
    return m


def picture(pose, block_centre, size, yaw, noise=0.0, seed=0, tilt=None):
    """Depth (m) of a table at z 0 with a block (size [l, w, h], turned by yaw) on it."""
    rng = np.random.default_rng(seed)
    u, v = np.meshgrid(np.arange(K["width"], dtype=float), np.arange(K["height"], dtype=float))
    rays = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u)], -1)
    d = rays @ pose[:3, :3].T                        # ray directions in the base frame
    o = pose[:3, 3]
    depth = np.empty(u.shape)
    l, w, h = size
    c, s = math.cos(yaw), math.sin(yaw)
    for name, z_plane in (("table", 0.0), ("top", h)):
        if name == "table" and tilt:           # z = tilt[0] x + tilt[1] y
            n = np.array([-tilt[0], -tilt[1], 1.0])
            t = -(o @ n) / (d @ n)
        else:
            t = (z_plane - o[2]) / d[..., 2]
        hit = o + t[..., None] * d
        if name == "table":
            depth[:] = t
        else:
            rel = hit[..., :2] - block_centre
            a, b = rel @ [c, s], rel @ [-s, c]
            on = (np.abs(a) <= l / 2) & (np.abs(b) <= w / 2)
            depth[on] = t[on]
    return depth + rng.normal(0.0, noise, depth.shape)


def box_round(pose, block_centre, size, yaw):
    """The model's box: the block's top corners, projected, in 0..1000."""
    l, w, h = size
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [np.array([*block_centre, h]) + np.array([c * a - s * b, s * a + c * b, 0])
               for a in (-l / 2, l / 2) for b in (-w / 2, w / 2)]
    uv = project(to_frame(np.array(corners), np.linalg.inv(pose)), K)
    pad = 3
    return [int((uv[:, 1].min() - pad) / K["height"] * 1000), int((uv[:, 0].min() - pad) / K["width"] * 1000),
            int((uv[:, 1].max() + pad) / K["height"] * 1000), int((uv[:, 0].max() + pad) / K["width"] * 1000)]


@pytest.mark.parametrize("turn", [0.0, 90.0])
def test_a_block_is_found_where_it_is_and_taken_across_its_short_side(turn):
    pose = looking_down(0.45, 0.0, 0.40, turn)
    centre, size, yaw = np.array([0.46, 0.03]), (0.075, 0.030, 0.015), math.radians(30)
    depth = picture(pose, centre, size, yaw, noise=0.0008)
    found = locate(depth, K, pose, K, pose, box_round(pose, centre, size, yaw))
    assert found is not None
    assert found.centre == pytest.approx(centre, abs=0.004)
    assert found.top == pytest.approx(0.015, abs=0.002) and found.table == pytest.approx(0.0, abs=0.001)
    assert found.width == pytest.approx(0.030, abs=0.006) and found.length == pytest.approx(0.075, abs=0.006)
    # The fingers close along the short side: 30 + 90 degrees (either way round).
    assert abs(math.cos(found.closing - (yaw + math.pi / 2))) == pytest.approx(1.0, abs=0.01)


def test_nothing_above_the_table_in_the_box_is_nothing_found():
    pose = looking_down(0.45, 0.0, 0.40)
    depth = picture(pose, np.array([0.46, 0.03]), (0.03, 0.03, 0.03), 0.0, noise=0.0008)
    assert locate(depth, K, pose, K, pose, [10, 10, 80, 80]) is None     # a corner of bare table


def test_it_is_gripped_halfway_up_but_never_with_the_fingertips_on_the_table():
    """Once closed on it, the fingertips end up halfway up the object, or ``tip``
    above the surface: the grip point (the fingertips closed all the way) goes
    lower by how much higher they stay at the object's width."""
    from gen3.gripper import rise
    tall = Found([0, 0], top=0.10, table=0.0, length=0.03, width=0.03, closing=0.0, points=100)
    flat = Found([0, 0], top=0.015, table=0.0, length=0.03, width=0.03, closing=0.0, points=100)
    wide = Found([0, 0], top=0.015, table=0.0, length=0.12, width=0.10, closing=0.0, points=100)
    assert grip_height(tall, tip=0.02) == pytest.approx(0.05 - rise(0.03))
    assert grip_height(flat, tip=0.02) == pytest.approx(0.02 - rise(0.03))
    assert rise(0.03) == pytest.approx(0.001, abs=3e-4)
    assert grip_height(wide, tip=0.02) == pytest.approx(0.02 - rise(0.10))   # 11 mm lower
    assert grip_height(wide, tip=0.02, gripper="2f85") == pytest.approx(0.02)


def test_the_2f140s_fingertips_drop_as_robotiqs_manual_says():
    """Robotiq's manual (figures 6-3, 6-4): 209.8 mm open, 233.3 mm closed."""
    from gen3.gripper import rise
    assert rise(0.140) == pytest.approx(0.2333 - 0.2098, abs=1e-3)
    assert rise(0.0) == 0.0 and rise(0.05) < rise(0.10) < rise(0.14)


def test_the_fingers_in_front_of_the_camera_are_not_the_object():
    """Closed, the fingers hang in the picture above the object: points at or above
    the grip point are the hand's own."""
    pose = looking_down(0.45, 0.0, 0.40)
    centre, size = np.array([0.46, 0.03]), (0.15, 0.045, 0.02)
    depth = picture(pose, centre, size, 0.0, noise=0.0008)
    box = box_round(pose, centre, size, 0.0)
    # A finger: a patch of the box much nearer the camera, at the grip point's height.
    v0, u0 = int(box[0] / 1000 * K["height"]), int(box[1] / 1000 * K["width"])
    depth[v0:v0 + 15, u0:u0 + 40] = 0.40 - 0.25
    found = locate(depth, K, pose, K, pose, box, hand=0.25)
    assert found.top == pytest.approx(0.02, abs=0.002)
    assert found.width == pytest.approx(0.045, abs=0.006)


def test_on_a_tilted_seat_the_object_is_measured_from_the_seat_round_it():
    """A seat tilted by 6 degrees changes height by centimetres across the picture,
    more than a remote stands: the surface is fitted round the object."""
    pose = looking_down(0.45, 0.0, 0.40)
    centre, size = np.array([0.46, 0.03]), (0.16, 0.045, 0.0)
    slope = (0.06, 0.09)
    depth = picture(pose, centre, size, 0.0, noise=0.0008, tilt=slope)
    # the remote: 17 mm above the tilted seat, where the box is
    box = box_round(pose, centre, (0.16, 0.045, 0.0), 0.0)
    table_there = slope[0] * centre[0] + slope[1] * centre[1]
    on_top = picture(pose, centre, (0.16, 0.045, table_there + 0.017), 0.0, noise=0.0008)
    depth = np.minimum(depth, on_top)
    found = locate(depth, K, pose, K, pose, box)
    assert found is not None
    assert found.top - found.table == pytest.approx(0.017, abs=0.003)
    assert found.centre == pytest.approx(centre, abs=0.006)


def test_of_the_two_ways_round_the_one_the_wrist_is_nearer():
    """move_to(yaw) closes the fingers along the flange's x, across yaw. Asked to
    close along y with the hand at theta_z 1.6 (flange x along the base's x), of
    yaw 0 and 180 it takes the one a quarter turn of the wrist away, not three."""
    from gen3.place import nearest_yaw
    from gen3.poses import fingers_down, rotation
    tool = [0.5, -0.3, 0.0, -180.0, 0.1, 1.6]
    for closing in (math.pi / 2, -math.pi / 2):
        yaw = nearest_yaw(closing, tool)
        flange_x = rotation(fingers_down(yaw))[:, 0]
        assert abs(flange_x @ [0.0, 1.0, 0.0]) == pytest.approx(1.0, abs=1e-6)   # closes along y
        turn = math.remainder(fingers_down(yaw)[2] - tool[5], 360.0)
        assert abs(turn) <= 90.0 + 1e-6


# ---- the whole command, against a fake arm, camera and model ------------------------
class FakeArm:
    """Grip point at (0.45, 0, z), fingers down; the colour and depth cameras
    0.2 m above it looking down. ``holds``: what holding() answers, in turn."""
    CAMERA_ABOVE = 0.20

    def __init__(self, holds):
        self.x, self.y, self.z = 0.45, 0.0, 0.30
        self.holds, self.log, self.last_error = list(holds), [], None

    def connect(self):
        return self

    def close(self):
        self.log.append("close")

    def set_gripper(self, g):
        self.log.append(f"gripper {g:.2f}")
        return True

    def tool_point(self):
        return np.array([self.x, self.y, self.z])

    def tool_pose(self):
        return [self.x, self.y, self.z, 180.0, 0.0, 0.0]

    def reach(self, pose):
        self.x, self.y, self.z = pose[0], pose[1], pose[2]
        self.log.append(f"reach y {pose[1]:.3f}")
        return True

    def camera_intrinsics(self, sensor):
        return dict(K)

    def camera_pose(self, sensor):
        return looking_down(self.x, self.y, self.z + self.CAMERA_ABOVE).tolist()

    def move_to(self, point, yaw):
        self.x, self.y, self.z = point
        self.log.append(f"move z {point[2]:.3f}")
        return True

    def holding(self):
        self.log.append("holding?")
        return self.holds.pop(0) if len(self.holds) > 1 else self.holds[0]

    def home(self):
        self.log.append("home")
        return True


@pytest.fixture
def command(monkeypatch, tmp_path):
    import gen3.camera
    import gen3.place
    import gen3.remote
    centre, size = np.array([0.46, 0.03]), (0.12, 0.04, 0.016)

    def run(holds, extra=()):
        arm = FakeArm(holds)
        pose = lambda: looking_down(arm.x, arm.y, arm.z + arm.CAMERA_ABOVE)  # noqa: E731

        class Stream:
            def __init__(self, *a, **k):
                self.error = None

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        class Color(Stream):
            def wait_newer(self, *a):
                return np.zeros((K["height"], K["width"], 3), np.uint8)

        class Depth(Stream):
            def wait_newer(self, *a):
                return (picture(pose(), centre, size, 0.0, noise=0.0005) * 1000).astype(np.uint16)

        monkeypatch.setattr(gen3.remote, "RemoteArm", lambda host, port: arm)
        monkeypatch.setattr(gen3.camera, "ColorStream", Color)
        monkeypatch.setattr(gen3.camera, "DepthStream", Depth)
        monkeypatch.setattr(gen3.place, "ask_box",
                            lambda *a, **k: box_round(pose(), centre, size, 0.0))
        monkeypatch.setenv("GEMINI_API_KEY", "test")
        try:
            code = gen3.place.main(["the remote", "--yes", "--hover", "0.05",
                                    "--out", str(tmp_path), *extra])
        except SystemExit as e:
            code = str(e)
        return code, arm.log
    return run


def test_it_looks_moves_the_camera_above_looks_again_and_picks(command):
    code, log = command([True])
    assert code == 0
    # look; camera straight above it (0.31 m up); look again; hover, down, close,
    # lift, Home
    # (down to 0.007: once closed on the 40 mm remote its fingertips stay 1.8 mm
    # higher than closed all the way, so the grip point goes that much lower)
    # (opened to 0.54 above it: 40 mm and 15 mm each side, not the 14 cm the
    # 2F-140 opens to)
    assert log == ["gripper 0.00", "move z 0.133", "gripper 0.00", "move z 0.067",
                   "gripper 0.54", "move z 0.007", "gripper 1.00", "holding?", "move z 0.067",
                   "home", "holding?", "close"]


def test_the_second_look_is_from_straight_above_and_far_enough_for_the_ring_round_it():
    from gen3.place import viewing_distance
    assert viewing_distance(0.124, [K]) == pytest.approx(2 * 0.124 * 330 / 270)
    assert viewing_distance(0.01, [K]) == pytest.approx(0.18)       # the depth camera's least


def test_closed_on_nothing_it_looks_again_from_straight_above_and_tries_again(command):
    code, log = command([False, True])
    assert code == 0
    assert log.count("holding?") == 3 and log.count("home") == 1      # the last: at Home
    assert log.index("gripper 1.00") < log.index("gripper 0.00", log.index("gripper 1.00"))  # opened


def test_closed_on_nothing_twice_it_stops_without_going_home(command):
    code, log = command([False, False])
    assert "closed on nothing again" in code
    assert "home" not in log and log.count("holding?") == 2


def test_the_camera_check_finds_the_object_in_the_same_place_from_two_hand_positions(
        command, capsys):
    code, log = command([True], ["--check-camera", "0.05"])
    assert code == 0 and log.count("reach y 0.050") == 1 and log[-2] == "reach y 0.000"
    line = [l for l in capsys.readouterr().out.splitlines() if "moved by" in l][0]
    dx, dy = (float(v) for v in line.split("(")[1].split(")")[0].split(","))
    assert abs(dx) < 0.5 and abs(dy) < 0.5             # cm


def test_from_a_slant_it_looks_first_then_points_down_with_it_in_the_middle_of_the_picture():
    """Seen at a slant off to the side, the object would leave the picture if the
    hand turned down where it is: it looks first, then goes where, the hand
    pointing down, the object is in the middle of the picture, even though the
    calibration puts the camera's axis a third of the way down it."""
    from gen3.place import centre_camera, viewing_distance
    from gen3.poses import fingers_down, rotation
    k = dict(K, cy=90.0)                                   # axis a third of the way down

    class Arm:
        last_error = None
        moves = []
        def tool_pose(self):
            return [0.45, 0.0, 0.30, -145.0, 0.0, 0.0]       # 35 deg off straight down
        def tool_point(self):
            return np.array([0.45, 0.0, 0.30])
        def move_to(self, point, yaw):
            self.moves.append((np.array(point), yaw))
            return True

    class Args:
        yes = True
    arm = Arm()
    hand_now = rotation(arm.tool_pose()[3:6])
    on_hand = np.array([0.0, 0.056, -0.155])               # the camera on the hand
    looking = np.diag([-1.0, -1.0, 1.0])                   # its frame in the hand's
    camera = np.eye(4)
    camera[:3, :3], camera[:3, 3] = hand_now @ looking, arm.tool_point() + hand_now @ on_hand
    obj = np.array([0.60, 0.10, 0.02])
    assert centre_camera(arm, Args(), (obj[:2], obj[2], 0.12), camera, [k])
    point, yaw = arm.moves[0]
    hand = rotation(fingers_down(yaw))
    at, turned = point + hand @ on_hand, hand @ looking
    uv = project(to_frame(obj[None], np.linalg.inv(np.block([[turned, at[:, None]],
                                                              [np.zeros((1, 3)), 1]]))), k)[0]
    assert uv == pytest.approx([k["width"] / 2, k["height"] / 2], abs=1e-6)   # in the middle
    assert (turned.T @ (obj - at))[2] == pytest.approx(viewing_distance(0.12, [k]))
