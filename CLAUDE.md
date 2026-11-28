# CLAUDE.md

A general-purpose Python layer for the lab's Kinova Gen3 (7-DOF, vision module,
Robotiq 2F-140): one interface (`gen3/arm.py`), backends behind it. Used by other
repositories (first: `~/learn-BTs-from-video`'s `kinova_executor`), so keep it free
of anything task- or project-specific.

- `gen3/arm.py`: the interface and `Cancelled`. Motions block, return bool (why a False: `last_error`;
  the arm's `KServerException` is a False, not raised), take a
  `cancel` Event (stop the arm, raise `Cancelled`). Callers rely on that to preempt.
  Also `follow` (waypoints), `move_until_contact`/`send_twist` (velocity),
  `reachable`/`joints_for` (IK), `camera_intrinsics`; every backend owes them.
- `gen3/poses.py`: grip point ↔ flange (`tcp_offset`), fingers-down angles
  `(180, 0, yaw − 90)`. From the thesis, checked against its MuJoCo model, not yet
  on the arm.
- `gen3/kortex.py`: the Kortex Python API backend. `kortex_api` is imported only
  inside methods, so the package imports without it.
- `gen3/testing.py`: a stand-in for `kortex_api` (messages and client). Keep it in
  step with every Kortex call `kortex.py` makes; `tests/test_kortex_real_messages.py`
  checks the same calls against Kinova's real message classes.
- `gen3/camera.py`: the vision module: colour (OpenCV) and depth streams, camera mounts
  on the flange (kortex_description), deproject/project/to_frame. Depth is 16-bit mm in
  GStreamer's RTP payload (`rtpgstdepay`): read through `gst-launch-1.0`, Kinova's driver's
  pipeline; `tests/gst/run.sh` checks it against a fake RTSP server in the image.
- `gen3/sim.py` + `gen3/models/`: `make_arm("sim")`, MuJoCo: the 7-DOF arm (thesis model
  from kortex_description), the 2F-140 (gen3/models/robotiq_2f140) mounted as the URDF does, cameras at
  CAMERA_MOUNTS with the D410 noise model. Moves like the Kortex controller (solve the
  whole path, refuse before moving). `time_scale=None`: time passes only inside waits
  (tests). Renderers are per thread and closed in their thread (else a segfault at exit).
- `gen3/bringup.py`: `python -m gen3.bringup`, once per setup: pre-flight, gripper readings,
  force noise, slow touches at marked table spots (or `--paper`: jogged by hand); saves
  `calibration/gen3.json` (git-ignored), read by projects with `load()` / `table_z()`.
  `max_press` is the one chosen limit; everything saved is measured.
- `gen3/serve.py` + `gen3/remote.py`: the arm over a TCP socket (JSON lines, whitelisted
  methods) for callers that cannot load kortex_api (its protobuf 3.20 pin clashes with theirs).
  `RemoteArm` is an `Arm`; `stop()` uses its own connection.
- `gen3/capture.py`: `python -m gen3.capture`, read-only: colour, depth, poses and
  calibration per viewpoint, for perception work off the arm.
- The ROS 2 side (a `ros` backend on ros2_kortex + MoveIt 2, its Docker environment, and the Foxglove viewer) is on the `ros` branch, a MIGRATION TODO; main has no ROS.

Environment: `kortex_api` 2.8.0 (the newest 2.x; 3.x is for Link arms, no TCP transport, refused by `connect()`) pins protobuf ≤ 3.20: pure Python above 3.10.
Versions: the newest wherever nothing holds them back: `.venv` and `docker/kortex.Dockerfile` are Python
3.15; `requires-python >= 3.12` and numpy >= 1.26 (Ubuntu 24.04's, and ROS 2 Jazzy's on the `ros` branch). Tests: `.venv/bin/python -m pytest -q tests`. `connect()` time-limits the Kortex TCP connect (`connect_timeout_s`), which otherwise has none.

Nothing has run on the real arm yet: README "Before trusting it on the arm" lists
what to check first.
