"""Pick up a named object: look, find it, take it, go Home.

    python -m gen3.place "the red cube"                 # asks before it goes down
    python -m gen3.place "the red cube" --look-only     # finds it and says where; no motion

Run where the depth stream can be read (GStreamer: the gen3-kortex image), as a
client of gen3.serve, with GEMINI_API_KEY set:

    docker run --rm -it -v ~/gen3:/opt/gen3:ro -v "$PWD/captures":/captures \\
        -e PYTHONPATH=/opt/gen3 -e GEMINI_API_KEY gen3-kortex \\
        python -m gen3.place "the red cube" --server host.docker.internal:9900 --out /captures/place

1. look      from where the arm is now, even at a slant: a colour and a depth
             picture, and where the cameras were, for roughly where the object is;
             then the hand pointing down with the camera straight above the object,
             as high as it takes for the object and the surface round it to fit
             in the picture, and a second look there
2. find      a vision-language model (Gemini, one call) draws a box round the named
             object in the colour picture
3. locate    the depth points that fall in that box and stand above the surface
             round it are the object; the surface is a plane fitted to the points
             just outside the box (it may tilt), and "above" is beyond the depth's
             own scatter on it. Their top face gives the object's centre, height,
             and which way it lies
4. hover     the grip point 10 cm above the object, fingers down and closing across
             its short side: you check by eye before it goes down
5. take      down so that, once closed on it, the fingertips are halfway up the
             object (never nearer the surface than ``--tip``): the grip point is the
             fingertips closed all the way, and the 2F-140's fingertips stay higher
             the wider it is open (gen3.gripper.rise); close, lift back to the hover
             height. Closed on nothing: the
             camera straight above it again, a fresh look, and one more try
6. Home      the arm's own stored Home, holding it

Each motion waits for Enter (q stops) unless --yes. What it saw and decided is
saved in --out: the colour picture with the box and the object's points on it,
and the numbers.
"""

import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from gen3.camera import MIN_DEPTH, deproject, depth_metres, project, to_frame

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent"
HOVER = 0.10           # m above the object's top: where it stops for you to check
SCATTER = 3.0          # depth points this many robust deviations above the table count as on it
# m each side of the object the fingers open beyond its width: the thesis's
# tolerance on where a part lies (takeover_kinova.authoring.TOLERANCE); the camera
# measured the remote 3 mm narrow (its rounded edges) and placed it within 2 mm.
SPARE = 0.015


@dataclass
class Found:
    """Where the object is, in the arm's base frame (m, rad)."""
    centre: list            # [x, y] of its top face
    top: float              # z of its top face
    table: float            # z of the table round it
    length: float           # along its long side
    width: float            # across it: what the fingers close on
    closing: float          # the direction the fingers close along: across the object
    points: int             # depth points on it


# ---- 2. find: the model's box ------------------------------------------------------
def ask_box(image_jpeg: bytes, name: str, model: str, api_key: str,
            timeout_s: float = 60.0) -> Optional[list]:
    """[ymin, xmin, ymax, xmax] in 0..1000 of the picture (Gemini's own boxes), or
    None if the model says the object is not in it."""
    schema = {"type": "OBJECT",
              "properties": {"seen": {"type": "STRING"}, "found": {"type": "BOOLEAN"},
                             "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
              "required": ["seen", "found", "box_2d"],
              "propertyOrdering": ["seen", "found", "box_2d"]}
    prompt = ("This picture is from a camera on a robot arm's wrist, looking down at a "
              "table; the robot's gripper fingers may show at the edge. Say in 'seen' what "
              f"lies on the table. Is {name} in the picture? If it is, set found to true and "
              "give box_2d, the tight box round it as [ymin, xmin, ymax, xmax] scaled to "
              "0-1000; if it is not, found false and box_2d empty.")
    body = {"contents": [{"parts": [{"text": prompt}, {"inline_data": {
                "mime_type": "image/jpeg", "data": base64.b64encode(image_jpeg).decode()}}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "responseSchema": schema}}
    request = urllib.request.Request(
        GEMINI_URL % model, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as e:      # the key is in a header: not in the message
        raise RuntimeError(f"HTTP {e.code} from the model: "
                           f"{e.read().decode(errors='replace')[:300]}") from None
    answer = json.loads(reply["candidates"][0]["content"]["parts"][0]["text"])
    print("model saw:", answer.get("seen", ""))
    box = answer.get("box_2d") or []
    if not answer.get("found") or len(box) != 4:
        return None
    return [int(v) for v in box]


# ---- 3. locate: the depth in the box -----------------------------------------------
def surface_round(xy: np.ndarray, z: np.ndarray):
    """The surface the object stands on, from points round it: a plane
    z = a x + b y + c (seats and tables tilt), fitted again without the points far
    off it (what else lies near), and the depth's scatter on it (a robust
    deviation). (coefficients, scatter) or None with too few points."""
    if len(z) < 3:
        return None
    a = np.column_stack([xy, np.ones(len(z))])
    keep = np.ones(len(z), dtype=bool)
    for _ in range(5):
        if keep.sum() < 3:
            return None
        coef, *_ = np.linalg.lstsq(a[keep], z[keep], rcond=None)
        off = np.abs(z - a @ coef)
        spread = max(1.4826 * float(np.median(off[keep])), 1e-4)
        keep = off <= SCATTER * spread
    return coef, spread


def locate(depth_m: np.ndarray, depth_k: dict, depth_pose: np.ndarray,
           color_k: dict, color_pose: np.ndarray, box: list,
           hand: Optional[float] = None) -> Optional[Found]:
    """The object from the depth points that fall in ``box`` (Gemini's
    [ymin, xmin, ymax, xmax], 0..1000 of the colour picture) and stand above the
    surface round it. Poses: 4x4, camera frame -> base frame (arm.camera_pose).
    ``hand``: the grip point's z; what the camera sees at or above it is the
    gripper's own fingers (the camera looks down past them), never the object.

    The surface is fitted to the points in a ring round the box (as wide as half
    the box on each side): a picture can hold the floor, a chair's arm and a
    tilted seat, and only the surface next to the object is what it stands on."""
    pts = _points(depth_m, depth_k, depth_pose, hand)
    if len(pts) == 0:
        return None
    inside, near = _box_masks(pts, color_k, color_pose, box)
    surface = surface_round(pts[near, :2], pts[near, 2])
    if surface is None:
        return None
    coef, spread = surface
    height = pts[:, 2] - np.column_stack([pts[:, :2], np.ones(len(pts))]) @ coef
    on = inside & (height > SCATTER * spread)
    if on.sum() < 3:
        return None
    # Its top face: the points at its most common height there.
    top_h = float(np.median(height[on]))
    face = on & (np.abs(height - top_h) <= SCATTER * spread)
    xy = pts[face, :2] if face.sum() >= 3 else pts[on, :2]
    mean = xy.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((xy - mean).T))
    major, minor = vectors[:, 1], vectors[:, 0]
    along, across = (xy - mean) @ major, (xy - mean) @ minor
    centre = mean + major * (along.max() + along.min()) / 2 + minor * (across.max() + across.min()) / 2
    table = float(coef[0] * centre[0] + coef[1] * centre[1] + coef[2])
    return Found(centre=centre.tolist(), top=table + top_h, table=table,
                 length=float(along.max() - along.min()),
                 width=float(across.max() - across.min()),
                 closing=float(math.atan2(minor[1], minor[0])), points=int(on.sum()))


def _points(depth_m, depth_k, depth_pose, hand):
    """Depth points in the base frame, the hand's own (at or above the grip point) left out."""
    pts = to_frame(deproject(depth_m, depth_k), depth_pose).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return pts if hand is None else pts[pts[:, 2] < hand]


def _box_masks(pts, color_k: dict, color_pose: np.ndarray, box: list):
    """Which points fall in the model's box in the colour picture, and which in the
    ring round it (as wide as half the box on each side)."""
    uv = project(to_frame(pts, np.linalg.inv(color_pose)), color_k)
    ymin, xmin, ymax, xmax = box
    u0, u1 = xmin / 1000 * color_k["width"], xmax / 1000 * color_k["width"]
    v0, v1 = ymin / 1000 * color_k["height"], ymax / 1000 * color_k["height"]
    du, dv = (u1 - u0) / 2, (v1 - v0) / 2
    inside = (uv[:, 0] >= u0) & (uv[:, 0] <= u1) & (uv[:, 1] >= v0) & (uv[:, 1] <= v1)
    near = (uv[:, 0] >= u0 - du) & (uv[:, 0] <= u1 + du) & \
        (uv[:, 1] >= v0 - dv) & (uv[:, 1] <= v1 + dv) & ~inside
    return inside, near


def rough(depth_m, depth_k, depth_pose, color_k, color_pose, box,
          hand: Optional[float] = None):
    """Roughly where the object is, from any view, even a slanted one: the
    middle of the depth points in the box, its highest point there, and its size
    (the box's larger side at their distance). (centre [x, y], top, size) or None."""
    pts = _points(depth_m, depth_k, depth_pose, hand)
    inside, _ = _box_masks(pts, color_k, color_pose, box)
    if inside.sum() < 3:
        return None
    on = pts[inside]
    distance = float(np.median(to_frame(on, np.linalg.inv(color_pose))[:, 2]))
    ymin, xmin, ymax, xmax = box
    size = max((xmax - xmin) / 1000 * color_k["width"] * distance / color_k["fx"],
               (ymax - ymin) / 1000 * color_k["height"] * distance / color_k["fy"])
    return np.median(on[:, :2], axis=0), float(on[:, 2].max()), float(size)


def viewing_distance(size: float, cameras) -> float:
    """How far above the object the cameras look from: far enough that it spans at
    most half of each picture (so the ring round it that the surface is fitted to
    is in view too), and never nearer than the depth camera sees."""
    need = [2 * size * k[f] / k[side] for k in cameras
            for f, side in (("fx", "width"), ("fy", "height"))]
    return max(MIN_DEPTH, *need)


def nearest_yaw(closing: float, tool_pose) -> float:
    """The yaw for move_to that closes the fingers along ``closing`` (rad), of the
    two that do, the one the hand is nearer now: a parallel gripper closes the
    same either way round, and the other may be a half turn of the wrist away.
    move_to(yaw) closes the fingers across yaw, along the flange's x (gen3.poses;
    checked on the lab's arm 2026-11-24), so the yaw is ``closing`` + 90 deg.
    ``tool_pose``: the arm's [x, y, z, theta_x, theta_y, theta_z]."""
    from gen3.poses import rotation
    flange_x = rotation(tool_pose[3:6])[:, 0]
    now = math.atan2(flange_x[1], flange_x[0]) + math.pi / 2     # the hand's yaw now
    yaw = closing + math.pi / 2
    best = min((yaw, yaw + math.pi), key=lambda y: abs(math.remainder(y - now, 2 * math.pi)))
    return math.remainder(best, 2 * math.pi)


def grip_height(found: Found, tip: float, gripper: str = "2f140") -> float:
    """Where the grip point goes for the fingertips to end up halfway up the
    object, but never nearer the surface than ``tip``, once closed on it. The grip
    point is the fingertips closed all the way (gen3.gripper); closed on the
    object they stay higher by the rise at its width, so the grip point goes that
    much lower. (Open, on the way down, they are higher still.)"""
    from gen3.gripper import rise
    fingertips = max((found.top + found.table) / 2, found.table + tip)
    return fingertips - rise(found.width, gripper)


# ---- the run ------------------------------------------------------------------------
def _scaled(k: dict, width: int, height: int) -> dict:
    """Intrinsics for a picture of this size (the stream may differ from the
    resolution the calibration was given at)."""
    if not k.get("width") or (k["width"], k["height"]) == (width, height):
        return dict(k, width=width, height=height)
    sx, sy = width / k["width"], height / k["height"]
    return dict(k, width=width, height=height, fx=k["fx"] * sx, fy=k["fy"] * sy,
                cx=k["cx"] * sx, cy=k["cy"] * sy)


def _ask(text: str, yes: bool) -> None:
    if yes:
        print(text)
        return
    if input(text + " [Enter to go, q to stop] ").strip().lower().startswith("q"):
        raise SystemExit("stopped")


def _save(out: str, rgb: np.ndarray, box: Optional[list], marks, record: dict,
          raw_depth: Optional[np.ndarray] = None) -> None:
    import cv2
    os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if raw_depth is not None:                 # 16-bit millimetres, as the stream gives it
        cv2.imwrite(os.path.join(out, f"{stamp}_depth.png"), raw_depth)
        cv2.imwrite(os.path.join(out, f"{stamp}_color.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    picture = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = picture.shape[:2]
    if box:
        ymin, xmin, ymax, xmax = box
        cv2.rectangle(picture, (int(xmin / 1000 * w), int(ymin / 1000 * h)),
                      (int(xmax / 1000 * w), int(ymax / 1000 * h)), (0, 255, 255), 2)
    for u, v in marks:
        cv2.circle(picture, (int(u), int(v)), 4, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(out, f"{stamp}.jpg"), picture)
    with open(os.path.join(out, f"{stamp}.json"), "w") as f:
        json.dump(record, f, indent=1)
    print("saved", os.path.join(out, stamp + ".jpg/.json"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("name", help='the object, as you would say it: "the red cube"')
    p.add_argument("--server", default="localhost:9900", help="gen3.serve's host:port")
    p.add_argument("--ip", default="192.168.1.10", help="the arm, for the camera streams")
    p.add_argument("--model", default="gemini-3.5-flash")
    p.add_argument("--tip", type=float, default=0.005,
                   help="m: the least gap left between the fingertips and the surface once "
                        "closed (a ruler's uncertainty on the server's --tcp-offset)")
    p.add_argument("--gripper", default="2f140", choices=["2f140", "2f85"],
                   help="the Robotiq gripper on the arm: its stroke, and how far its "
                        "fingertips rise as it opens (gen3.gripper)")
    p.add_argument("--look-only", action="store_true", help="find it and say where; no motion")
    p.add_argument("--hover", type=float, default=HOVER,
                   help="m above the object's top where it stops for you to check")
    p.add_argument("--check-camera", type=float, default=None, metavar="DY",
                   help="look, move the hand DY m along y, look again, move back: the two "
                        "positions of the object agree if the camera's pose on the arm is "
                        "right (turned the wrong way, they differ by about 2 DY)")
    p.add_argument("--yes", action="store_true", help="do not ask before each motion")
    p.add_argument("--out", default="captures/place")
    args = p.parse_args(argv)
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise SystemExit("set GEMINI_API_KEY")

    from gen3.camera import ColorStream, DepthStream
    from gen3.remote import RemoteArm
    host, port = args.server.rsplit(":", 1)
    arm = RemoteArm(host, int(port)).connect()
    depth_k = arm.camera_intrinsics("depth")
    # The streams stay open for the whole run: the camera refuses a new session
    # while the last one is still closing ("Could not write to resource").
    color = ColorStream(args.ip)
    depth = DepthStream(args.ip, depth_k["width"], depth_k["height"])
    streams = (color, depth)
    try:
        # The first look from wherever the hand is, even at a slant: it only has to
        # say roughly where the object is.
        found, approx, camera, cameras = look(arm, args, api_key, streams)
        if args.check_camera is not None:
            found = _checked(found, args)
            start = arm.tool_pose()
            moved = list(start)
            moved[1] += args.check_camera
            _ask(f"hand {args.check_camera * 100:.0f} cm along y, same height and angle", args.yes)
            if not arm.reach(moved):
                raise SystemExit(f"could not move: {arm.last_error}")
            again = _checked(look(arm, args, api_key, streams)[0], args)
            arm.reach(start)
            d = np.subtract(again.centre, found.centre)
            print(f"the object moved by ({d[0] * 100:+.1f}, {d[1] * 100:+.1f}) cm between the "
                  f"two looks: about 0 if the camera's pose is right, about "
                  f"(0, {-2 * args.check_camera * 100:+.0f}) cm if it is turned the wrong way")
            return 0
        if args.look_only:
            if approx is not None:
                print(f"it would look again from {viewing_distance(approx[2], cameras):.2f} m "
                      "straight above it")
            return 0
        # The second look, from straight above it: the one the grasp goes by.
        if approx is None:
            raise SystemExit("no depth in the model's box")
        first, start = found, arm.tool_pose()
        if centre_camera(arm, args, approx, camera, cameras):
            try:
                found = look(arm, args, api_key, streams)[0]
            except SystemExit as lost:                    # the model does not see it
                print(f"{lost}: from above it is lost")
                found = None
            if found is None and first is not None:
                print("going by the first look")
                found = first
            elif found is None:
                arm.reach(start)
                raise SystemExit("lost from above, and the first look did not make it out: "
                                 "back where it was seen; stopped")
        found = _checked(found, args)
        retried = False
        while True:
            # 4. hover: of the two ways round, the one the wrist is nearer
            x, y = found.centre
            yaw = nearest_yaw(found.closing, arm.tool_pose())
            z = grip_height(found, args.tip, args.gripper)
            above = [x, y, found.top + args.hover]
            _ask(f"hover {args.hover * 100:.0f} cm above it at ({x:.3f}, {y:.3f}, "
                 f"{above[2]:.3f})", args.yes)
            if not arm.move_to(above, yaw):
                raise SystemExit(f"could not get above it: {arm.last_error}")
            # Open no wider than it needs (the 2F-140 opens to 14 cm, and would
            # land a pad on what lies beside): its width and SPARE each side.
            from gen3.gripper import closing_for
            arm.set_gripper(closing_for(found.width + 2 * SPARE, args.gripper))
            # 5. take
            _ask(f"check the fingers are over it; down to z {z:.3f} and close", args.yes)
            if not arm.move_to([x, y, z], yaw):
                arm.move_to(above, yaw)
                raise SystemExit(f"could not go down: {arm.last_error}")
            arm.set_gripper(1.0)
            held = arm.holding()
            arm.move_to(above, yaw)
            if held:
                break
            # Closed on nothing: the camera straight above where it is now thought
            # to be, a fresh look, and one more try (as asked: reposition, recheck).
            arm.set_gripper(0.0)
            if retried:
                raise SystemExit("closed on nothing again after looking again: stopped")
            retried = True
            print("the fingers closed on nothing; looking again from straight above it")
            _, _, camera, cameras = look(arm, args, api_key, streams)
            centre_camera(arm, args, (found.centre, found.top, found.length), camera, cameras)
            found = _checked(look(arm, args, api_key, streams)[0], args)
        # 6. Home
        _ask("holding it; to Home", args.yes)
        if not arm.home():
            raise SystemExit(f"could not get Home: {arm.last_error}")
        print("done: at Home, holding", args.name, "" if arm.holding() else "(lost it on the way!)")
        return 0
    finally:
        color.close()
        depth.close()
        arm.close()


def look(arm, args, api_key: str, streams):
    """1-3: pictures from where the arm is, the model's box, the object in the
    depth. (Found, how far above its top the colour camera was); SystemExit if it
    is not found."""
    import cv2
    color, depth = streams
    # The fingers open: closed, they hang across the bottom of the picture.
    arm.set_gripper(0.0)
    hand = float(arm.tool_point()[2])
    depth_k, color_k = arm.camera_intrinsics("depth"), arm.camera_intrinsics("color")
    # Frames that arrive after the arm has stopped here: the newest of each.
    now = time.monotonic()
    rgb, raw = color.wait_newer(now, 30.0), depth.wait_newer(now, 30.0)
    if rgb is None or raw is None:
        raise SystemExit("no new picture in 30 s from the %s stream (%s)" % (
            "colour" if rgb is None else "depth",
            (color.error if rgb is None else depth.error) or "it sent nothing"))
    color_pose = np.asarray(arm.camera_pose("color"))
    depth_pose = np.asarray(arm.camera_pose("depth"))
    color_k = _scaled(color_k, rgb.shape[1], rgb.shape[0])
    depth_k = _scaled(depth_k, raw.shape[1], raw.shape[0])
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    box = ask_box(jpeg.tobytes(), args.name, args.model, api_key)
    record = {"name": args.name, "box_2d": box, "tool_pose": arm.tool_pose(), "hand": hand,
              "color_pose": color_pose.tolist(), "depth_pose": depth_pose.tolist(),
              "color_k": color_k, "depth_k": depth_k}
    if box is None:
        _save(args.out, rgb, None, [], record, raw)
        raise SystemExit(f"the model does not see {args.name}")
    found = locate(depth_metres(raw), depth_k, depth_pose, color_k, color_pose, box, hand)
    approx = rough(depth_metres(raw), depth_k, depth_pose, color_k, color_pose, box, hand)
    record["found"] = asdict(found) if found else None
    record["rough"] = None if approx is None else {
        "centre": approx[0].tolist(), "top": approx[1], "size": approx[2]}
    marks = []
    if found:
        c = np.array([*found.centre, found.top])
        marks = [project(to_frame(c[None], np.linalg.inv(color_pose)), color_k)[0]]
    _save(args.out, rgb, box, marks, record, raw)
    if found is not None:
        x, y = found.centre
        print(f"{args.name}: centre ({x:.3f}, {y:.3f}), top {found.top:.3f} (table "
              f"{found.table:.3f}), {found.length * 1000:.0f} x {found.width * 1000:.0f} mm, "
              f"fingers close along {math.degrees(found.closing):.0f} deg, {found.points} points")
    elif approx is not None:
        print(f"{args.name}: roughly at ({approx[0][0]:.3f}, {approx[0][1]:.3f}), about "
              f"{approx[2] * 1000:.0f} mm; it does not stand out of the surface from this view")
    return found, approx, color_pose.copy(), (color_k, depth_k)


def centre_camera(arm, args, approx, camera, cameras) -> bool:
    """The hand pointing straight down (keeping its turn about the vertical) with
    the object in the middle of the colour picture, as far away as
    viewing_distance says. The camera sits at a fixed place on the hand, so where
    it ends up follows from where the grip point goes and how the hand is turned.
    The middle of the picture is not where the camera's axis meets it (the arm's
    calibration puts that a third of the way down): the object is put where the
    picture's middle looks. ``camera``: the colour camera's 4x4 pose now. False if
    the arm could not get there."""
    from gen3.poses import fingers_down, rotation
    (cx, cy), top, size = approx
    k = cameras[0]
    distance = viewing_distance(size, cameras)
    camera = np.asarray(camera, dtype=float)
    pose = arm.tool_pose()
    now = rotation(pose[3:6])
    grip = np.asarray(arm.tool_point(), dtype=float)
    on_hand = now.T @ (camera[:3, 3] - grip)               # where the camera is on the hand
    turned = now.T @ camera[:3, :3]                         # and which way it looks
    yaw = math.atan2(now[1, 0], now[0, 0]) + math.pi / 2   # keeps the turn about the vertical
    hand = rotation(fingers_down(yaw))
    # The ray through the picture's middle, in the camera's frame, at that distance.
    ray = np.array([(k["width"] / 2 - k["cx"]) / k["fx"],
                    (k["height"] / 2 - k["cy"]) / k["fy"], 1.0])
    # The fingertips hang below the camera: as close as the sensor allows, a short
    # object would have them in the table (a tiger head lying down: the grip point
    # at z -0.025). The camera goes back along its line of sight until they stay
    # HOVER above the object's top.
    rising = -(hand @ turned @ ray)[2]                     # grip point height per metre back
    target = None
    for _ in range(3):
        wanted = np.array([cx, cy, top]) - hand @ turned @ (ray * distance)
        target = wanted - hand @ on_hand
        short = top + HOVER - target[2]
        if short <= 0 or rising <= 0:
            break
        distance += short / rising
    _ask(f"hand pointing down, camera {distance:.2f} m from it with it in the middle of the "
         f"picture: hand to ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})", args.yes)
    if arm.move_to(target.tolist(), yaw):
        return True
    print(f"could not get the camera above it ({arm.last_error}); looking from here")
    return False


def _checked(found: Optional[Found], args) -> Found:
    if found is None:
        raise SystemExit("nothing stands out of the surface in that box")
    from gen3.gripper import stroke
    if found.width >= stroke(args.gripper):
        raise SystemExit(f"{found.width * 1000:.0f} mm across: wider than the gripper opens")
    return found


if __name__ == "__main__":
    sys.exit(main())
