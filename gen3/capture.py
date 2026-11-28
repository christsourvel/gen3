"""Save what the wrist camera sees, with where it was, to work on perception off
the arm.

    python -m gen3.capture --ip 192.168.1.10 --out captures/bench
    python -m gen3.capture --ip 192.168.1.10 --out captures/quick --once
    python -m gen3.capture --sim --out captures/sim --once      # no arm: the MuJoCo arm

Read-only: a second Kortex session that sends no commands and leaves the servoing
mode alone (connect(read_only=True)), so it runs beside the Web App or whatever
drives the arm. Jog the arm to a viewpoint (Web App, joystick), let go, press
Enter: once the joints have stopped, it takes the first frames after that and
saves

    NNN_color.png    the colour picture, as the stream gives it
    NNN_depth.png    the depth: 16-bit PNG, millimetres, 0 where there is none
    NNN.json         when; the grip point's and the flange's pose; the joints;
                     each camera's pose (4x4, optical frame in the base frame)

and once, calibration.json: both cameras' intrinsics, the depth-colour
extrinsics, the mounts used (gen3.camera.CAMERA_MOUNTS), the arm's status.

Needs OpenCV (pip install -e '.[camera]') and, for depth, GStreamer
(gst-launch-1.0); the gen3-kortex image has both. --no-depth or --no-color leaves
one out.
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np


def wait_still(arm, tolerance_deg: float = 0.05, interval_s: float = 0.15,
               timeout_s: float = 15.0) -> bool:
    """Until no joint moves more than ``tolerance_deg`` in ``interval_s``."""
    end = time.monotonic() + timeout_s
    before = np.asarray(arm.joint_positions())
    while time.monotonic() < end:
        time.sleep(interval_s)
        now = np.asarray(arm.joint_positions())
        moved = np.abs((now - before + 180.0) % 360.0 - 180.0)   # 359.9 -> 0.1 is 0.2
        if moved.max(initial=0.0) <= tolerance_deg:
            return True
        before = now
    return False


def calibration(arm) -> dict:
    from gen3.camera import CAMERA_MOUNTS
    record = {"mounts": {k: {"xyz": list(v[0]), "rpy": list(v[1])} for k, v in CAMERA_MOUNTS.items()},
              "tcp_offset": arm.tcp_offset, "status": arm.status()}
    for name, read in (("color", lambda: arm.camera_intrinsics("color")),
                       ("depth", lambda: arm.camera_intrinsics("depth")),
                       ("extrinsics", arm.camera_extrinsics)):
        try:
            record[name if name == "extrinsics" else f"intrinsics_{name}"] = read()
        except Exception as e:       # no vision module, or a call the firmware lacks
            record[name if name == "extrinsics" else f"intrinsics_{name}"] = None
            record.setdefault("errors", {})[name] = str(e)
    return record


def capture(arm, out: str, index: int, color=None, depth=None, timeout_s: float = 5.0) -> dict:
    """One viewpoint: wait for the arm to stop, take the first frame of each
    stream after that, save them and where the arm and cameras were."""
    import cv2
    from gen3.poses import flange_from_grip
    if not wait_still(arm):
        raise RuntimeError("the arm did not stop moving")
    t = time.monotonic()
    frames = {}
    for name, stream in (("color", color), ("depth", depth)):
        if stream is not None:
            frame = stream.wait_newer(t, timeout_s)
            if frame is None:
                raise RuntimeError(f"no {name} frame within {timeout_s} s"
                                   + (f" ({stream.error})" if stream.error else ""))
            frames[name] = frame
    pose = arm.tool_pose()
    record = {"index": index, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "tool_pose": pose, "flange_pose": flange_from_grip(pose, arm.tcp_offset),
              "joints": arm.joint_positions(),
              "camera_pose": {s: arm.camera_pose(s).tolist() for s in ("color", "depth")},
              "files": {}}
    if not wait_still(arm, timeout_s=0.5):
        raise RuntimeError("the arm moved while capturing; hold still and try again")
    stem = os.path.join(out, f"{index:03d}")
    if "color" in frames:
        cv2.imwrite(stem + "_color.png", cv2.cvtColor(frames["color"], cv2.COLOR_RGB2BGR))
        record["files"]["color"] = os.path.basename(stem + "_color.png")
    if "depth" in frames:
        cv2.imwrite(stem + "_depth.png", frames["depth"].astype(np.uint16))
        record["files"]["depth"] = os.path.basename(stem + "_depth.png")
        valid = frames["depth"] > 0
        record["depth_valid"] = float(valid.mean())
    with open(stem + ".json", "w") as f:
        json.dump(record, f, indent=2)
    return record


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ip", default="192.168.1.10")
    p.add_argument("--out", required=True, help="folder to save into (made if missing)")
    p.add_argument("--once", action="store_true", help="one capture now, then exit")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--no-depth", action="store_true")
    p.add_argument("--udp", action="store_true", help="RTSP over UDP (default TCP)")
    p.add_argument("--sim", action="store_true",
                   help="the simulated arm (gen3.sim) over a table with a few boxes, no arm needed")
    p.add_argument("--ros", action="store_true",
                   help="the arm through ROS 2 (gen3.ros; ros/arm.launch.py running): MIGRATION TODO")
    args = p.parse_args(argv)

    from gen3 import make_arm
    os.makedirs(args.out, exist_ok=True)
    if args.sim:
        arm = make_arm("sim")
        for k, (x, y, rgba) in enumerate(((0.45, 0.08, (0.8, 0.2, 0.2, 1)),
                                          (0.52, -0.10, (0.2, 0.6, 0.3, 1)),
                                          (0.38, -0.02, (0.2, 0.3, 0.8, 1)))):
            arm.add_box(f"box_{k}", size=[0.05, 0.03, 0.04 + 0.01 * k], pos=[x, y],
                        yaw=0.4 * k, rgba=rgba)
        arm.connect()
        arm.move_to([0.45, 0.0, 0.35], 0.0)          # looking down at them
    elif args.ros:
        arm = make_arm("ros", ip=args.ip).connect(read_only=True)
    else:
        arm = make_arm("kortex", ip=args.ip).connect(read_only=True)
    color = depth = None
    try:
        cal = calibration(arm)
        with open(os.path.join(args.out, "calibration.json"), "w") as f:
            json.dump(cal, f, indent=2)
        s = cal["status"]
        print(f"connected (read-only): {s['arm_state']}, firmware {s['firmware']}")
        for name in ("intrinsics_color", "intrinsics_depth"):
            i = cal.get(name)
            print(f"  {name[11:]:5}: " + (f"{i['width']}x{i['height']}, fx {i['fx']:.1f}" if i else
                                          f"unavailable ({cal.get('errors', {}).get(name[11:])})"))
        streams = {} if args.sim else {"tcp": not args.udp}
        if not args.no_color:
            color = arm.color_stream(**streams)
        if not args.no_depth:
            depth = arm.depth_stream(**streams)
        index = 1 + max([int(n[:3]) for n in os.listdir(args.out) if n[:3].isdigit()
                         and n.endswith(".json")], default=0)
        while True:
            if not args.once:
                answer = input(f"[{index:03d}] jog the arm, let go, Enter to capture (q to quit): ")
                if answer.strip().lower() in ("q", "quit", "exit"):
                    break
            try:
                r = capture(arm, args.out, index, color, depth)
            except RuntimeError as e:
                print(f"  not saved: {e}")
                if args.once:
                    return 1
                continue
            pose = ", ".join(f"{v:.3f}" for v in r["tool_pose"][:3])
            extra = f", depth on {100 * r['depth_valid']:.0f}% of pixels" if "depth_valid" in r else ""
            print(f"  saved {index:03d}: grip point [{pose}]{extra}")
            index += 1
            if args.once:
                break
    finally:
        for stream in (color, depth):
            if stream is not None:
                stream.close()
        arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
