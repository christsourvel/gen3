"""The bringup (gen3.bringup): on the simulated arm it finds the table where the
fingertips meet it, reads a part's height from a touch, and refuses to touch when
the force reading is too noisy; against the stand-in it drives KortexArm, asks
before each descent and stops at q."""
import numpy as np
import pytest

from gen3 import bringup as b
from gen3 import make_arm

SPOTS = [[0.40, 0.15], [0.40, -0.15], [0.60, 0.0]]


def test_the_corner_is_where_a_flat_stretch_turns_into_a_rise():
    t = np.arange(20.0)
    f = np.r_[np.full(12, 0.3), 0.3 + 2.0 * np.arange(1, 9)]
    assert b.corner(t, f) == 11
    assert b.corner(t[:13], np.r_[np.zeros(12), 9.0]) == 11    # a step: the last flat reading


def test_a_plane_through_touches_on_a_tilted_table():
    touches = [{"spot": [x, y], "contact_z": 0.02 + 0.01 * x - 0.02 * y}
               for x, y in SPOTS + [[0.5, 0.05]]]
    p = b.plane(touches)
    assert (p["z0"], p["dz_dx"], p["dz_dy"]) == pytest.approx((0.02, 0.01, -0.02))
    assert p["max_residual"] == pytest.approx(0.0, abs=1e-12)
    assert b.table_z({"table": {"plane": p}}, 0.5, 0.1) == pytest.approx(0.02 + 0.005 - 0.002)
    one = b.plane(touches[:1])                 # one spot: a level table through it
    assert one["dz_dx"] == one["dz_dy"] == 0.0 and one["z0"] == touches[0]["contact_z"]


pytest.importorskip("mujoco")


@pytest.fixture
def sim():
    arm = make_arm("sim", time_scale=None, depth_noise=0.0)     # the force reading is noisy
    arm.add_box("block", size=[0.04, 0.04, 0.025], pos=[0.50, -0.05])
    with arm:
        yield arm


def test_on_the_simulated_arm_the_touches_agree_and_the_table_is_level(sim, tmp_path):
    record = b.bringup(sim, SPOTS, start_z=0.05, repeats=2, rest_samples=30, say=lambda _: None)
    g = record["gripper"]
    assert g["holding_range"][0] < g["holding_range"][1]
    p = record["table"]["plane"]
    assert p["spots"] == 3 and p["tilt_deg"] < 0.05 and p["max_residual"] < 2e-4
    z = [t["contact_z"] for t in record["table"]["touches"]]
    assert max(z) - min(z) < 5e-4 and 0.0 < p["z0"] < 0.05     # the fingertips reach below the grip point
    assert record["moving_noise"]["max_change"] < record["settings"]["max_press"]
    saved = b.save(record, tmp_path / "gen3.json")
    assert b.table_z(b.load(saved), 0.5, 0.0) == pytest.approx(p["z0"] + 0.5 * p["dz_dx"])


def test_a_touch_reads_a_parts_height_above_the_table(sim):
    """What a project then does with it: touch a part's top, subtract the table."""
    kw = dict(start_z=0.07, depth=0.10, speed=0.01, max_press=10.0, dt=0.01, settle_samples=20)
    table = b.descend(sim, [0.50, 0.08], **kw)["contact_z"]
    top = b.descend(sim, [0.50, -0.05], **kw)["contact_z"]
    assert top - table == pytest.approx(0.025, abs=1e-3)


def test_it_will_not_go_near_the_table_when_the_force_is_as_noisy_as_the_limit():
    arm = make_arm("sim", time_scale=None, depth_noise=0.0, force_noise=4.0)
    with arm:
        with pytest.raises(RuntimeError, match="could not be told"):
            b.bringup(arm, SPOTS, start_z=0.05, max_press=5.0, rest_samples=50,
                      say=lambda _: None)
        assert arm.tool_point()[2] == pytest.approx(0.05, abs=1e-3)   # still above the first spot


def test_no_spots_no_bringup(sim):
    with pytest.raises(ValueError, match="spot"):
        b.bringup(sim, [])


# ---- KortexArm, against the stand-in ---------------------------------------------------
@pytest.fixture
def rig():
    from gen3.poses import TCP_OFFSET
    from gen3.testing import standin
    with standin() as fake:
        fake.contact_z = 0.02 + TCP_OFFSET          # the flange's height when the fingertips touch
        arm = make_arm("kortex", speed=0.05, move_timeout_s=1.0).connect()
        yield arm, fake
        arm.close()


def test_through_kortex_it_asks_before_each_descent_and_finds_the_table(rig):
    arm, fake = rig
    asked = []
    record = b.bringup(arm, SPOTS[:1], start_z=0.03, speed=0.05, repeats=2, rest_samples=5,
                       ask=lambda q: asked.append(q) or "", say=lambda _: None)
    assert len(asked) == 3 and all("descend" in q for q in asked)    # two repeats, one at half speed
    assert record["table"]["plane"]["z0"] == pytest.approx(0.02, abs=2e-3)
    assert record["status"]["firmware"] == "2.8.0"
    assert fake.twist is None                                       # stopped after each descent


def test_through_kortex_q_stops_before_any_descent(rig):
    arm, fake = rig
    with pytest.raises(KeyboardInterrupt):
        b.bringup(arm, SPOTS[:1], start_z=0.03, rest_samples=5, ask=lambda q: "q",
                  say=lambda _: None)
    assert not fake.twists


def test_with_paper_it_reads_where_you_jogged_to_and_never_descends(rig):
    arm, fake = rig

    def jog(question):
        arm.move_to([0.40, 0.15, 0.021], 0.0)        # you, at the joystick
        return ""
    record = b.bringup(arm, SPOTS[:1], start_z=0.03, paper=True, repeats=2, rest_samples=5,
                       ask=jog, say=lambda _: None)
    assert record["table"]["plane"]["z0"] == pytest.approx(0.021)
    assert not fake.twists and "moving_noise" not in record


def test_a_new_bringup_keeps_the_camera_shift(tmp_path):
    """The camera's shift is measured apart from a bringup: saving a new bringup
    over the file keeps it."""
    from gen3 import bringup as b
    path = tmp_path / "gen3.json"
    path.write_text('{"camera_shift": [0.005, 0.0, 0.01], "camera_shift_measured": "ruler"}')
    b.save({"table": {"plane": {"z0": 0.02}}}, path)
    saved = b.load(path)
    assert saved["camera_shift"] == [0.005, 0.0, 0.01] and saved["camera_shift_measured"] == "ruler"
    assert saved["table"]["plane"]["z0"] == 0.02
