"""Measure, once per setup, what any project needs to know about this arm on its
table before it trusts a touch, and save it to a file the projects read.

    python -m gen3.bringup --ip 192.168.1.10 --spot 0.40,0.15 --spot 0.40,-0.15 --spot 0.60,0
    python -m gen3.bringup --ip 192.168.1.10 --spot 0.45,0 --paper     # no contact force at all
    python -m gen3.bringup --sim --spot 0.40,0.15 --spot 0.40,-0.15 --spot 0.60,0 --yes

Spots are [x, y] in the arm's base frame (m): bare places on the table, marked,
within reach. In order:

1. Pre-flight: status() (firmware, faults, servoing mode, protection zones);
   faults cleared; Home.
2. Gripper: open fully and close on nothing, ``repeats`` times; the finger
   readings at both ends. ``holding`` is then: stopped strictly between the
   largest open reading and the smallest closed-on-nothing one.
3. Force noise at rest: ``rest_samples`` readings of tool_force() with the arm
   still, fingers closed, in the air above the first spot. If the noise already
   reaches ``max_press`` a touch could not be told from it: stop here, before
   going near the table.
4. Table: at each spot, ``repeats`` times, fingers closed, a straight descent at
   ``speed`` from ``start_z`` down at most ``depth``, stopping when the estimated
   force has changed by ``max_press``. Where the force began to rise (a flat
   stretch, then a rise: the corner of the best two-piece fit) is where the
   fingertips met the table; the grip point's height there is saved. A noise
   spike in free air would stop a descent too, at a height that has nothing to
   do with the table: the repeats at each spot are there to show it (each
   touch's distance from the plane is printed and saved; rerun if one is far
   off). At the first spot, once more at half the speed: if the two heights
   differ by more than the repeats do, the reading lags the motion. A plane
   through all touches: how level the table is to the arm.
   ``--paper`` instead: you jog the arm down (Web App, joystick) until a sheet of
   paper under the closed fingertips is just pinched, and press Enter.
5. Save: when, the arm's status, every reading, and the results.

The descents press on the table with at most about ``max_press`` (plus what the
arm adds while it stops); on the arm, each descent waits for Enter first. Have a
hand on the e-stop, protection zones set in the Web App, and start slow.

``max_press`` is a limit you choose (how hard the fingertips may press on the
table), not a measurement; everything else saved is measured.
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

from gen3.arm import Arm, wait


def default_path() -> Path:
    """GEN3_CALIBRATION, or calibration/gen3.json in this checkout (git-ignored)."""
    env = os.environ.get("GEN3_CALIBRATION")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "calibration" / "gen3.json"


def load(path=None) -> dict:
    """What a bringup saved. FileNotFoundError, with what to run, if none was."""
    p = Path(path) if path else default_path()
    if not p.exists():
        raise FileNotFoundError(f"no calibration at {p}: run python -m gen3.bringup first")
    with open(p) as f:
        return json.load(f)


def table_z(calibration: dict, x: float, y: float) -> float:
    """Where the grip point is, in the base frame, when the closed fingertips meet
    the table at [x, y]: the plane through the touches (their mean if fewer than
    three spots were touched)."""
    p = calibration["table"]["plane"]
    return p["z0"] + p["dz_dx"] * x + p["dz_dy"] * y


# ---- measuring ----------------------------------------------------------------------
def _pause(arm: Arm, seconds: float) -> None:
    sleep = getattr(arm, "sleep", None)        # the simulation's time passes only in waits
    sleep(seconds) if sleep else wait(seconds)


def _clock(arm: Arm) -> Callable[[], float]:
    return getattr(arm, "now", time.monotonic)


def gripper_readings(arm: Arm, repeats: int) -> dict:
    opened, closed = [], []
    for _ in range(repeats):
        arm.set_gripper(0.0)
        opened.append(arm.gripper_position())
        arm.set_gripper(1.0)
        closed.append(arm.gripper_position())
    if None in opened or None in closed:
        raise RuntimeError("the arm does not report the gripper's position")
    if max(opened) >= min(closed):
        raise RuntimeError(f"open readings {opened} overlap closed ones {closed}")
    return {"open": opened, "closed_on_nothing": closed,
            "holding_range": [max(opened), min(closed)]}


def rest_forces(arm: Arm, samples: int, dt: float) -> np.ndarray:
    out = []
    for _ in range(samples):
        out.append(np.asarray(arm.tool_force(), dtype=float))
        _pause(arm, dt)
    return np.array(out)


def noise(forces: np.ndarray) -> dict:
    """How far the readings stray from their mean (N): the largest, and per axis."""
    mean = forces.mean(axis=0)
    return {"samples": len(forces), "mean": mean.tolist(),
            "std": forces.std(axis=0).tolist(),
            "max_change": float(np.max(np.linalg.norm(forces - mean, axis=1)))}


def corner(t: Sequence[float], f: Sequence[float]) -> int:
    """The index where a flat stretch ends and a rise begins: the split of ``f``
    over ``t`` into a constant and then a straight line with the least squared
    error. The last flat sample's index."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    n = len(f)
    if n < 3:
        raise ValueError("too few readings to find where the force rose")
    best, at = np.inf, n - 2
    for k in range(1, n - 1):           # f[:k + 1] flat, f[k + 1:] the rise
        flat = f[:k + 1]
        err = float(np.sum((flat - flat.mean()) ** 2))
        tr, fr = t[k + 1:], f[k + 1:]
        if len(fr) >= 2:
            a, b = np.polyfit(tr, fr, 1)
            err += float(np.sum((fr - (a * tr + b)) ** 2))
        if err < best:
            best, at = err, k
    return at


def descend(arm: Arm, spot: Sequence[float], start_z: float, depth: float, speed: float,
            max_press: float, dt: float, settle_samples: int) -> dict:
    """One touch at ``spot``: see the module's step 4. Returns the readings and
    ``contact_z``, or raises RuntimeError saying what went wrong (the arm is then
    back at ``start_z``)."""
    x, y = float(spot[0]), float(spot[1])
    if not arm.move_to([x, y, start_z], 0.0):
        raise RuntimeError(f"cannot reach [{x}, {y}, {start_z}]: {arm.last_error}")
    arm.set_gripper(1.0)
    still = rest_forces(arm, settle_samples, dt)
    zero = still.mean(axis=0)
    clock = _clock(arm)
    t0 = clock()
    ts, zs, fs, why = [], [], [], None
    if not arm.send_twist([0.0, 0.0, -speed]):
        raise RuntimeError(f"the arm refused the descent: {arm.last_error}")
    try:
        deadline = t0 + 2 * depth / speed + 2.0
        while True:
            _pause(arm, dt)
            z = float(arm.tool_point()[2])
            change = float(np.linalg.norm(np.asarray(arm.tool_force(), float) - zero))
            ts.append(clock() - t0), zs.append(z), fs.append(change)
            if change >= max_press:
                break
            if z <= start_z - depth:
                why = f"nothing met within {depth} m"
                break
            if clock() > deadline:
                why = "no contact before the time limit"
                break
    finally:
        arm.stop()
    arm.move_to([x, y, start_z], 0.0)
    record = {"spot": [x, y], "speed": speed, "t": ts, "z": zs, "force_change": fs,
              "rest_noise": noise(still)}
    if why:
        raise RuntimeError(why)
    k = corner(ts, fs)
    free = float(max(fs[:k + 1]))
    record.update(contact_z=float(zs[k]), free_air_max_change=free,
                  free_air_samples=k + 1)
    return record


def plane(touches: List[dict]) -> dict:
    xy = np.array([t["spot"] for t in touches], float)
    z = np.array([t["contact_z"] for t in touches], float)
    spots = np.unique(xy, axis=0)
    if len(spots) >= 3 and np.linalg.matrix_rank(np.c_[spots, np.ones(len(spots))]) == 3:
        a = np.c_[np.ones(len(z)), xy]
        (z0, gx, gy), *_ = np.linalg.lstsq(a, z, rcond=None)
    else:
        z0, gx, gy = float(z.mean()), 0.0, 0.0
    residual = z - (z0 + gx * xy[:, 0] + gy * xy[:, 1])
    for t, r in zip(touches, residual):
        t["off_plane"] = float(r)
    return {"z0": float(z0), "dz_dx": float(gx), "dz_dy": float(gy),
            "tilt_deg": float(np.degrees(np.arctan(np.hypot(gx, gy)))),
            "spots": len(spots), "max_residual": float(np.max(np.abs(residual)))}


def bringup(arm: Arm, spots: Sequence[Sequence[float]], start_z: float = 0.10,
            depth: float = 0.15, speed: float = 0.01, max_press: float = 10.0,
            repeats: int = 2, rest_samples: int = 100, dt: float = 0.01,
            paper: bool = False, ask: Optional[Callable[[str], str]] = None,
            say: Callable[[str], None] = print) -> dict:
    """Steps 1-4 on a connected arm; the record to save. ``ask``: asked before
    each descent (and, with ``paper``, to say when the paper is pinched); None
    asks nothing (the simulation). Answering q stops."""
    if not spots:
        raise ValueError("give at least one spot: a bare, marked place on the table")

    def confirm(question: str) -> None:
        if ask is not None and ask(question).strip().lower() in ("q", "quit", "n", "no"):
            raise KeyboardInterrupt("stopped at your answer")

    status = arm.status()
    if status["arm_state"] != "ARMSTATE_SERVOING_READY":
        say(f"arm state {status['arm_state']}: clearing faults")
        arm.clear_faults()
        if not arm.ready():
            raise RuntimeError(f"the arm is not ready: {arm.status()['arm_state']}")
    record = {"when": datetime.datetime.now().isoformat(timespec="seconds"),
              "status": {k: status.get(k) for k in ("arm_state", "servoing", "firmware", "api",
                                                    "protection_zones")},
              "tcp_offset": getattr(arm, "tcp_offset", None),
              "settings": {"spots": [list(map(float, s)) for s in spots], "start_z": start_z,
                           "depth": depth, "speed": speed, "max_press": max_press,
                           "repeats": repeats, "rest_samples": rest_samples, "dt": dt,
                           "paper": paper}}
    say(f"1. pre-flight: {status['arm_state']}, firmware {status['firmware']}; going Home")
    if not arm.home():
        raise RuntimeError(f"Home failed: {arm.last_error}")

    record["gripper"] = g = gripper_readings(arm, repeats)
    say(f"2. gripper: open {g['open']}, closed on nothing {g['closed_on_nothing']}")

    x, y = spots[0]
    if not arm.move_to([float(x), float(y), start_z], 0.0):
        raise RuntimeError(f"cannot reach above the first spot: {arm.last_error}")
    arm.set_gripper(1.0)
    record["rest_noise"] = n = noise(rest_forces(arm, rest_samples, dt))
    say(f"3. force at rest: strays up to {n['max_change']:.2f} N from its mean "
        f"({rest_samples} readings)")
    if not paper and n["max_change"] >= max_press:
        raise RuntimeError(f"the force reading strays {n['max_change']:.2f} N at rest, as much "
                           f"as the press limit ({max_press} N): a touch could not be told "
                           f"from noise. Not touching the table.")

    touches = []
    plan = [(s, speed) for s in spots for _ in range(repeats)]
    if not paper:
        plan.insert(repeats, (spots[0], speed / 2))
    for spot, v in plan:
        sx, sy = float(spot[0]), float(spot[1])
        if paper:
            if not arm.move_to([sx, sy, start_z], 0.0):
                raise RuntimeError(f"cannot reach above [{sx}, {sy}]: {arm.last_error}")
            arm.set_gripper(1.0)
            confirm(f"   at [{sx}, {sy}]: jog down until the paper under the fingertips is "
                    f"just pinched, then Enter (q stops) ")
            z = float(arm.tool_point()[2])
            touches.append({"spot": [sx, sy], "contact_z": z, "paper": True})
            arm.move_to([sx, sy, start_z], 0.0)
        else:
            confirm(f"   descend at [{sx}, {sy}] from z {start_z} m at {1000 * v:.0f} mm/s, "
                    f"stopping at {max_press} N? Enter (q stops) ")
            touches.append(descend(arm, spot, start_z, depth, v, max_press, dt, rest_samples))
        say(f"4. touched at [{sx}, {sy}]: grip point at z {1000 * touches[-1]['contact_z']:.1f} mm")
    full = [t for t in touches if paper or t["speed"] == speed]
    record["table"] = {"touches": touches, "plane": plane(full)}
    if not paper:
        first = [t["contact_z"] for t in full if t["spot"] == [float(x), float(y)]]
        slow = [t["contact_z"] for t in touches if t["speed"] != speed]
        repeat_spread = float(max(first) - min(first)) if len(first) > 1 else None
        record["table"]["speed_effect"] = {
            "full_minus_half_speed": float(np.mean(first) - slow[0]),
            "repeat_spread": repeat_spread}
        free = [c for t in full for c in t["force_change"][:t["free_air_samples"]]]
        record["moving_noise"] = {"samples": len(free), "max_change": float(max(free))}
    p = record["table"]["plane"]
    for t in full:
        say(f"   [{t['spot'][0]}, {t['spot'][1]}]: z {1000 * t['contact_z']:.2f} mm, "
            f"{1000 * t['off_plane']:+.2f} mm off the plane")
    if not paper:
        e = record["table"]["speed_effect"]
        say(f"   at half speed the first spot reads {1000 * e['full_minus_half_speed']:+.2f} mm "
            f"against the full-speed touches' mean (they spread "
            f"{1000 * (e['repeat_spread'] or 0):.2f} mm)")
        say(f"   force while moving in free air: up to {record['moving_noise']['max_change']:.2f} N")
    say(f"   table: z {1000 * p['z0']:.1f} mm at the base, tilted {p['tilt_deg']:.2f} deg, "
        f"touches within {1000 * p['max_residual']:.2f} mm of the plane")
    return record


def save(record: dict, path=None) -> Path:
    """The record to the file; what was measured apart from a bringup (the camera's
    shift) kept from the file it replaces."""
    p = Path(path) if path else default_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        with open(p) as f:
            old = json.load(f)
        for key in ("camera_shift", "camera_shift_measured"):
            if key in old and key not in record:
                record = {**record, key: old[key]}
    with open(p, "w") as f:
        json.dump(record, f, indent=2)
    return p


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default="192.168.1.10")
    p.add_argument("--sim", action="store_true", help="the simulated arm, no arm needed")
    p.add_argument("--ros", action="store_true",
                   help="the arm through ROS 2 (gen3.ros; ros/arm.launch.py running): MIGRATION TODO")
    p.add_argument("--spot", action="append", default=[], metavar="X,Y",
                   help="a bare, marked place on the table, base frame (m); several")
    p.add_argument("--start-z", type=float, default=0.10,
                   help="height each descent starts from (m, base frame): above the table")
    p.add_argument("--depth", type=float, default=0.15, help="how far a descent may go (m)")
    p.add_argument("--speed", type=float, default=0.01, help="descent speed (m/s)")
    p.add_argument("--max-press", type=float, default=10.0,
                   help="stop a descent once the force has changed this much (N): your limit")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--rest-samples", type=int, default=100)
    p.add_argument("--paper", action="store_true",
                   help="no descents: you jog down until a sheet of paper is pinched")
    p.add_argument("--yes", action="store_true", help="do not ask before each descent")
    p.add_argument("--out", default=None, help=f"where to save (default {default_path()})")
    args = p.parse_args(argv)
    spots = [[float(v) for v in s.split(",")] for s in args.spot]

    from gen3 import make_arm
    if args.sim:
        arm = make_arm("sim", time_scale=None)
    elif args.ros:
        arm = make_arm("ros", ip=args.ip, speed=0.05)
    else:
        arm = make_arm("kortex", ip=args.ip, speed=0.05,
                       username=os.environ.get("GEN3_USERNAME", "admin"),
                       password=os.environ.get("GEN3_PASSWORD", "admin"))
    ask = None if (args.yes and not args.paper) else input
    try:
        with arm:
            record = bringup(arm, spots, args.start_z, args.depth, args.speed, args.max_press,
                             args.repeats, args.rest_samples, paper=args.paper, ask=ask)
            record["backend"] = ("sim" if args.sim else f"ros {args.ip}" if args.ros
                                 else f"kortex {args.ip}")
            print(f"5. saved to {save(record, args.out)}")
    except (RuntimeError, KeyboardInterrupt) as e:
        print(f"stopped, nothing saved: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
