# gen3

A Kinova Gen3 (the lab's: 7-DOF) with a Robotiq gripper (the lab's: 2F-140) behind one Python interface, for any project
that drives the lab's arm.

```python
from gen3 import make_arm

with make_arm("kortex", ip="192.168.1.10", speed=0.05) as arm:   # stops and disconnects on exit
    arm.home()
    arm.move_to([0.45, 0.0, 0.10], yaw=0.0)     # grip point, fingers down
    arm.set_gripper(1.0)                         # waits until the fingers stop
    print(arm.holding(), arm.tool_pose())
```

| Backend | What | State |
|---|---|---|
| `kortex` | Kinova's Kortex Python API: one "reach pose" action per move, the arm's own controller | Tested against a stand-in and with the real `kortex_api` 2.8.0 messages; **not yet run on the arm** |
| `sim` | A MuJoCo simulation of the same 7-DOF arm, 2F-140 and vision module (MuJoCo Menagerie's Gen3 7-DOF; the 2F-140 written from Robotiq's own description, its fingertips checked against Robotiq's manual: gen3/gripper.py), moving as the arm's controller does | Runs here (Apple Silicon); 21 tests: motions, refusals, cancelling, gripper, contact, camera geometry exact to a millimetre, a pick and place. Says nothing about the real arm |
| `ros` | ros2_kortex + MoveIt 2 (collision-aware planning), same interface | Backend not written yet (a draft, MIGRATION TODO, is on the `ros` branch). Its environment builds and runs on x86-64 and arm64: `docker/ros2_kortex.Dockerfile` (ROS 2 Jazzy, Ubuntu 24.04, ros2_kortex's jazzy branch: what Kinova supports; Lyrical builds with `--build-arg ROS_DISTRO=lyrical --build-arg ROS2_KORTEX_REF=main`, but Kinova's `kortex_bringup` cannot configure its controllers there). The driver is not on apt for Jazzy, on any processor, so it is built from source. Upstream fetches Kinova's C++ library for x86-64 only; `docker/ros2_kortex/patch_arch.py` takes Kinova's arm64 build on arm64. Checked on Apple Silicon, 2026-11-28: the driver links with gcc 13, the library's messages and TCP transport run (`kortex_smoke_test`), and the fake-hardware bringup starts the arm and twist controllers; its gripper controller does not with the 2F-140, since Kinova's controllers file names the 2F-85's joint (`robotiq_85_left_knuckle_joint`; the 2F-140's is `finger_joint`). Not yet run against the arm |

A session uses one backend: under ros2_kortex the arm is in low-level servoing
and does not take the Kortex API's high-level actions.

## The interface (`gen3.arm.Arm`)

- `reach(pose)`, `move_to(point, yaw)`, `move_joints(degrees)`, `home()`, `rest()`, `stop()`
- `follow(poses, blend)`: several poses as one motion, corners rounded off within
  `blend` m; the arm checks the whole path first and does not move if any of it is
  out of reach
- `move_until_contact(direction, force, max_distance)`: straight and slow until the
  estimated tool force changes by `force` N (placing, finding a surface)
- `send_twist(linear, angular, frame)`: a velocity until `stop()` (teleoperation,
  servoing); returns at once
- `reachable(pose)`, `joints_for(pose)`: the arm's inverse kinematics, no motion
  (the end pose only, not the way there). `grip_pose(point, yaw)` is the pose
  `move_to` goes to, for these and `follow`
- `set_gripper(position)`, `gripper_position()`, `holding()`
- `tool_pose()`, `tool_point()`, `tool_force()`
- `camera_intrinsics(sensor)`: the vision module's calibration as the arm stores it
  (`gen3.camera.camera_matrix()` makes OpenCV's K and distortion of it);
  `camera_extrinsics()`: its depth-colour calibration; `camera_pose(sensor)`: the
  camera's optical frame in the base frame now (4x4)
- `status()` (arm state, servoing mode, firmware, API version, protection zones, pose, gripper; read-only, for a pre-flight check), `ready()`, `clear_faults()`

Each comes from one of Kinova's examples in
[Kinova-kortex2_Gen3_G3L](https://github.com/Kinovarobotics/Kinova-kortex2_Gen3_G3L)
(`api_python/examples`): 102 (moves, twist), 106 (gripper), 110 (waypoints), 111
(kinematics), 100/02 (protection zones), 500/01 (intrinsics), 000/04 (errors). Not
taken: sequences, joint speeds, low-level and torque control (low-level servoing,
1 kHz: not with high-level actions, not from Python over TCP), the interface
module's UART/GPIO/I2C/Ethernet bridges, vision sensor options.

Poses are of the **grip point** between the fingertips: `[x, y, z, theta_x,
theta_y, theta_z]`, metres and degrees, the Kortex API's angles. The flange
conversion (`tcp_offset`: to the fingertips closed all the way, 0.244 m for the 2F-140 with Robotiq's coupling, the manual's table 6.2.3) is done here; pass
`tcp_offset=0` if the gripper is set as the tool in the Web App. See
`gen3/poses.py` for the conventions.

Motions block and return True (got there) or False (refused, aborted, timed out).
`arm.last_error` then says why (e.g. `aborted: CONTROL_JOINT_POSITION_LIMIT`, or
the arm's `KServerException` when it refused the request).
Each takes `cancel`, a `threading.Event`: set it from another thread and the arm
stops and the call raises `Cancelled`. That is how a behavior tree preempts a
running action.

## Watching the arm (Foxglove)

`viewer/` publishes what the arm is doing: joint states from its feedback, the
7-DOF + 2F-140 model from `kortex_description`, and the vision module's colour
stream. `foxglove_bridge` serves it on port 8765. It opens a second, **read-only**
Kortex session (`connect(read_only=True)`: no commands, servoing mode left alone),
so it runs next to whatever drives the arm.

```bash
docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .   # once, about 10 min (ROS 2 Jazzy)
docker compose -f docker/compose.yaml up viewer                         # the arm at 192.168.1.10
GEN3_SOURCE=fake docker compose -f docker/compose.yaml up viewer        # no arm: a moving arm, test picture
```

In the Foxglove app: Open connection -> Foxglove WebSocket -> `ws://localhost:8765`,
then Layouts -> Import `viewer/foxglove_layout.json` (3D view, camera, joint plot). The
bridge speaks `foxglove.sdk.v1`, which current Foxglove versions use. With no arm
reachable the viewer waits and retries every 3 s, and shows the model with no pose
rather than a made-up one.

Checked on Apple Silicon, 2026-11-13, with a client speaking Foxglove's protocol:
joint states at 30 Hz, `/tf`, the model, camera frames at 10 Hz, and the meshes
served (`fetchAsset`). Not yet checked: the Foxglove app itself with the layout file,
and the real arm and camera (RTSP is read over TCP, which Docker's NAT passes).

## The wrist camera

`gen3.camera` reads both streams (no Kortex session needed) and turns pixels into
points:

```python
from gen3 import make_arm
from gen3.camera import ColorStream, DepthStream, deproject, depth_metres, to_frame

arm = make_arm("kortex").connect(read_only=True)
k = arm.camera_intrinsics("depth")                       # 480 x 270 by default
with DepthStream("192.168.1.10", k["width"], k["height"]) as depth:
    raw = depth.wait_newer(0.0)                          # uint16 millimetres, 0 = none
    points = to_frame(deproject(depth_metres(raw), k), arm.camera_pose("depth"))  # (H, W, 3), base frame
```

The colour stream is H.264 (OpenCV). The depth stream is 16-bit millimetres in
GStreamer's own RTP payload, which OpenCV and ffmpeg cannot read, so `DepthStream`
runs Kinova's own pipeline (`rtspsrc ! rtpgstdepay`, from ros2_kortex_vision)
through `gst-launch-1.0`: install GStreamer with its good plugins (`apt install
gstreamer1.0-tools gstreamer1.0-plugins-good`, `brew install gstreamer`), or use the
`gen3-kortex` image, which has it. Checked against a fake RTSP server serving a
known frame the way Kinova's is packed (`tests/gst/run.sh`, in the image): the
frames come out exact over TCP and UDP, and a stream of another size is an error,
not garbage. Not yet checked against the arm.

The cameras sit on the flange (`CAMERA_MOUNTS`, from kortex_description), looking
along the fingers. The depth camera is an Intel RealSense D410: nothing nearer
than about 0.18 m, and little on plain, untextured surfaces.

**Capturing for perception work off the arm**: `python -m gen3.capture --ip
192.168.1.10 --out captures/bench` (read-only; in the image, add `-v
"$PWD/captures":/captures --out /captures/bench`). Jog the arm to a viewpoint, let
go, press Enter: once the joints stop it saves the colour picture, the depth
(16-bit PNG, mm), the arm's and both cameras' poses, and once the calibration
(intrinsics, extrinsics, mounts, status).

## Install

`gen3` itself needs only numpy. The Kortex Python API is pure Python, so this backend runs on any machine, Apple Silicon included (the image is built and tested on arm64). The Kortex API is Kinova's wheel, not on PyPI, and
pins protobuf to 3.20 or older. Its compiled extension stops at Python 3.10, but newer Pythons run it
as pure Python: the tests pass on 3.15 (`.venv`, the image) and kortex_api loads on ROS 2 Jazzy's 3.12 (the viewer). (It calls the deprecated `datetime.utcfromtimestamp`, so a Python
that removes that will break it.) The pin clashes with a newer protobuf, so it gets its own environment:

```bash
# a local venv (Python 3.12 or newer; 3.15 here)
python3 -m venv .venv && .venv/bin/pip install -e . pytest \
  https://artifactory.kinovaapps.com/artifactory/generic-public/kortex/API/2.8.0/kortex_api-2.8.0.post5-py3-none-any.whl

# or the image, which a project extends with its own packages
docker build -f docker/kortex.Dockerfile -t gen3-kortex .
```

**Why 2.8.0 and not the newest Kortex API (3.4):** 2.8.0 is the newest 2.x, and the
Gen3 needs 2.x. Kortex API 3.x is for Kinova's Link arms: it talks MQTT (port 1883)
and UDP, has no TCP transport (the Gen3's port 10000), and drops calls gen3 uses
(`SendGripperCommand`, `GetMeasuredGripperMovement`, `ReadAllActions`,
`ExecuteActionFromReference`). Checked against the 3.4.0.15 wheel on 2026-11-13;
`connect()` refuses 3.x with that reason.

A project uses it with `pip install -e ~/gen3` in the environment that talks to
the arm, or by building on `gen3-kortex`.

## The simulated arm

```bash
.venv/bin/pip install -e '.[sim]'          # mujoco, opencv
.venv/bin/mjpython -m gen3.sim             # a pick and place in MuJoCo's window (macOS: mjpython)
python -m gen3.sim --no-view --fast        # the same, no window, as fast as it runs
python -m gen3.capture --sim --out captures/sim --once   # what the simulated camera sees
```

```python
from gen3 import make_arm

with make_arm("sim") as arm:                     # real time; time_scale=None: as fast as it runs
    arm.add_box("cube", size=[0.04, 0.04, 0.04], pos=[0.50, 0.05])   # [x, y]: resting on the table
    arm.move_to([0.50, 0.05, 0.12], yaw=0.0)
    print(arm.object_pose("cube"))               # the truth, to check perception against
```

The same calls as on the arm (`make_arm("sim", ip=...)` takes and ignores the real
arm's options, so a script switches with one word). Every target is solved along
the whole way first; a path out of reach, through a singularity or into a
protection zone (`zones=`) is refused unmoved, as the arm refuses. The joints are
position servos with the weight compensated, so the arm pushes on what it meets
with bounded force, and `tool_force()` is the contact force on the hand. The
cameras render where `CAMERA_MOUNTS` puts them at the vision module's default
sizes and fields of view, depth with the D410's errors (`depth_noise`, the
thesis's sensor model); `camera_intrinsics()` describes the render exactly.
`follow`'s `blend` is not simulated (it stops at each pose).

With `time_scale=None` time passes only inside calls that wait (motions, the
gripper, `arm.sleep()`), which makes tests exact and fast (the 21 take 3 s).

What it cannot tell you: anything in "Before trusting it on the arm" below. The
conventions, gripper readings, force noise, camera offsets and depth quality are
the model's.

## Bringup: once per setup, before trusting a touch

```bash
python -m gen3.bringup --ip 192.168.1.10 --spot 0.40,0.15 --spot 0.40,-0.15 --spot 0.60,0
python -m gen3.bringup --ip 192.168.1.10 --spot 0.45,0 --paper    # no contact force: you jog down onto paper
python -m gen3.bringup --sim --spot 0.40,0.15 --spot 0.40,-0.15 --spot 0.60,0 --yes
```

Measures what a project needs about this arm on its table and saves it to
`calibration/gen3.json` (git-ignored; `GEN3_CALIBRATION` or `--out` to move it).
Projects read it with `gen3.bringup.load()` and `table_z(cal, x, y)`.

1. pre-flight: `status()`, faults cleared, Home;
2. the gripper's readings fully open and closed on nothing (`holding_range` between them);
3. the force reading's noise at rest, fingers closed, in the air: if it already
   reaches `--max-press`, it stops here, before going near the table;
4. at each marked spot (base frame, bare table), twice, a slow straight descent with
   the fingers closed (1 cm/s), stopped once the force has changed by `--max-press`
   (10 N by default: a limit you choose, not a measurement). The grip point's height
   where the force began to rise is where the fingertips meet the table; once more at
   half speed at the first spot shows whether the reading lags the motion; a plane
   through the touches shows how level the table is to the arm;
5. saved: every reading, the arm's status, the date.

On the arm it asks before each descent (q stops). Hand on the e-stop, protection
zones set, and pick a `--start-z` above the table. Redo it when the arm, the table or
the fingertip pads change. Checked in the simulation (a touch on a 25 mm block reads
25 mm, within 1 mm) and against the stand-in; not yet run on the arm.

## The arm over a socket (for a process that cannot load the Kortex API)

`kortex_api` 2.8 pins protobuf 3.20, so it cannot share a process with a newer protobuf. So the
arm is served from where the API loads, and used from anywhere with the same calls:

```bash
docker run --rm -it -p 127.0.0.1:9900:9900 -v ~/gen3:/opt/gen3:ro -e PYTHONPATH=/opt/gen3 \
    -e GEN3_PASSWORD gen3-kortex python -m gen3.serve --host 0.0.0.0 --ip 192.168.1.10 --base 0,0,0.75
python -m gen3.serve --sim --scene boxes.yaml --base 0,0,0.75     # the simulated arm instead
```

```python
from gen3.remote import RemoteArm
with RemoteArm('localhost', 9900) as arm:      # any Python, numpy only
    arm.move_to([0.45, 0.0, 0.85], 0.0)
```

One JSON object per line each way; only the listed methods (`gen3.serve.METHODS`) can
be called; `stop()` goes on a connection of its own, so it gets through while a motion
runs. Safety: it listens on this machine only (`127.0.0.1`; in a container `--host
0.0.0.0` published on `127.0.0.1`, which other containers still reach as
`host.docker.internal`); a caller that goes away mid-motion (ends, crashes, loses the
network) has the arm stopped at once; every Cartesian move is capped at `--speed`
(0.05 m/s) and every joint move at `--joint-speed` (15 deg/s), both limits you choose. Tested against the stand-in and the simulated arm (`tests/test_remote.py`); not
yet run on the arm.

## Testing without the arm

`gen3.testing.standin()` replaces `kortex_api` with a stand-in arm (motions that
end, abort or hang; a gripper that closes on an object or on nothing; `Stop()`),
so code using `KortexArm` can be tested anywhere:

```python
from gen3 import make_arm
from gen3.testing import standin

with standin() as fake:
    fake.object_at = 0.5
    arm = make_arm("kortex").connect()
    assert arm.set_gripper(1.0) and arm.holding()
```

```bash
.venv/bin/python -m pytest -q tests
```

## Before trusting it on the arm

Still to be checked on the real arm, once:

0. The arm's firmware (Web App, About). Kinova pairs firmware and API releases
   ([Kinova-kortex2_Gen3_G3L](https://github.com/Kinovarobotics/Kinova-kortex2_Gen3_G3L),
   release table): Gen3 firmware 2.8.0 goes with API 2.8.0, which gen3 uses. On
   older firmware, update it or install the matching API (firmware 2.5.2: API 2.6.0).
1. The angle convention: `move_to(point, yaw)` puts the fingers down and closing across `yaw`.
   **Suspect:** `poses.py` assumes the fingers close along the flange's y (`YAW_OFFSET_DEG
   = -90`), but kortex_description mounts the 2F-85 on `end_effector_link` unrotated
   with its fingers on the link's x, and so does the simulation: there `move_to(p, 0)`
   closes the fingers along the base's y, a quarter turn from what is meant. If the
   arm agrees, `YAW_OFFSET_DEG` becomes 0. (The simulated Home reports the tool angles
   (90, 0, 90) Kortex reports there, so the URDF's tool frame looks like Kortex's.)
2. The finger values: 0 open, 1 closed. Kinova's own example (106-Gripper_command)
   uses the same convention, position mode, finger_identifier 1.
3. The `holding_range`: close on nothing (the bringup does), and on the thinnest object you grasp.
4. The frame `tool_force()` is reported in.
5. The rest posture (`REST_7DOF`, Kinova's retract posture from the Menagerie model).
6. `move_until_contact`: the estimated force's noise at rest and while moving, to
   set `force` (8 N is a guess), and how far past contact the arm presses at 2 cm/s
   (the bringup measures the noise and a touch's speed effect).
7. `follow` with a `blend`: the arm accepts the trajectory, and the corners it cuts.
8. `camera_intrinsics()` against the stream: the picture's size is the reported
   resolution (else pass the width to `camera_matrix`).
9. `status()["protection_zones"]` lists the zones set in the Web App.
10. The depth stream: `DepthStream` gives frames at the size `camera_intrinsics("depth")`
    reports, and a flat table comes out flat in the base frame (`deproject`,
    `to_frame`, `camera_pose("depth")`) at its measured height.
11. The camera frames: x to the right of the picture and y down (an object moved
    along the base's x moves the way `project()` says), and the depth camera's offset
    from the colour one: kortex_description (27.5, 9.6 mm), Kinova's vision driver
    (19.5, 5 mm) and the arm's `camera_extrinsics()` disagree; overlay depth edges
    on the colour picture to see which holds.

Start with `speed=0.05` and protection zones set in the Web App.

## Origin

The pose conventions and the 7-DOF rest posture come from the diploma thesis's
`takeover_kinova/kortex.py`. Added here: motions that can be cancelled, gripper
waits that end when the fingers stop, a holding range (that check treated an open
gripper as holding something), and the stand-in.
