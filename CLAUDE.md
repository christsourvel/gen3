# CLAUDE.md

A general-purpose Python layer for the lab's Kinova Gen3 (7-DOF, vision module,
Robotiq 2F-140): one interface (`gen3/arm.py`), backends behind it. Used by other
repositories (`~/learn-BTs-from-video`'s `kinova_executor`, and others that use
`gen3.sim`, `camera`, `gripper`, `poses` and helpers of `place`), so keep it free of
anything task- or project-specific.

- `gen3/arm.py`: the interface and `Cancelled`. Motions block, return bool (why a False: `last_error`;
  the arm's `KServerException` is a False, not raised), take a
  `cancel` Event (stop the arm, raise `Cancelled`). Callers rely on that to preempt.
  Also `follow` (waypoints), `move_until_contact`/`send_twist` (velocity),
  `reachable`/`joints_for` (IK), `camera_intrinsics`; the `ros` backend owes them too.
- `gen3/poses.py`: grip point ↔ flange (`tcp_offset`), fingers-down angles
  `(180, 0, yaw − 90)`. Checked on the lab's arm (2026-11-24: a pick, the
  wrist camera's view of the fingers): the fingers close along the flange's x.
- `gen3/kortex.py`: the Kortex Python API backend. `kortex_api` is imported only
  inside methods, so the package imports without it.
- `gen3/testing.py`: a stand-in for `kortex_api` (messages and client). Keep it in
  step with every Kortex call `kortex.py` makes; `tests/test_kortex_real_messages.py`
  checks the same calls against Kinova's real message classes.
- `gen3/camera.py`: the vision module: colour (OpenCV) and depth streams, camera mounts
  on the flange (kortex_description), deproject/project/to_frame. Depth is 16-bit mm in
  GStreamer's RTP payload (`rtpgstdepay`): read through `gst-launch-1.0`, Kinova's driver's
  pipeline; `tests/gst/run.sh` checks it against a fake RTSP server in the image.
- `gen3/sim.py` + `gen3/models/`: `make_arm("sim")`, MuJoCo: the 7-DOF arm (MuJoCo
  Menagerie's, `gen3/models/README.md`), the 2F-140 (gen3/models/robotiq_2f140) mounted as the URDF does, cameras at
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
- `gen3/gripper.py`: the 2F-140's fingertip height against its opening (`rise`, from Robotiq's
  linkage) and the command for an opening (`closing_for`, `width_at`).
- `gen3/place.py`: `python -m gen3.place "the red cube"`, an example on top of the interface,
  not part of it: a client of `gen3.serve`, Gemini (one call, `GEMINI_API_KEY`) boxes the
  object, depth locates it, the arm picks it up asking before each motion. Its helpers
  are used by other projects, so they are kept working: `SPARE`, `HOVER`, `SCATTER`,
  `GEMINI_URL`, `ask_box`, `surface_round`, `locate`, `rough`, `nearest_yaw`, `look`,
  `centre_camera`, `_scaled`, `_save`.
- `viewer/` + `docker/compose.yaml` (image `gen3-ros`, `docker/ros.Dockerfile`): the Foxglove viewer (ROS 2
  node publishing joint states and camera, robot_state_publisher, foxglove_bridge on 8765).
  Read-only session (`connect(read_only=True)`); `--source fake|standin` need no arm; with no
  arm it retries every 3 s. kortex_api (protobuf 3.20) lives in /opt/gen3-venv
  (system site packages for rclpy), apart from ROS's Python. The bridge (3.x) speaks
  `foxglove.sdk.v1`, not the older `foxglove.websocket.v1`.
- `gen3/ros.py` + `ros/arm.launch.py` + `docker/ros.Dockerfile`: `make_arm("ros")`, ros2_kortex +
  MoveIt 2, **MIGRATION TODO** (branch `ros`, unmerged; `ros/README.md` lists what to check on
  the arm). Passes against fake hardware (`tests/ros/run.sh`), never run on the arm. MoveIt
  solves paths and IK only (no collisions, as the Kortex backend); RosArm sends trajectories to
  joint_trajectory_controller itself and caps speed by measuring the path (compute_fk).
  `docker/ros2_kortex/patch_driver.py`: wrench export, single-level servoing not a fault. One
  backend per session. One image, `gen3-ros`, serves it and the viewer; its base is `docker/ros2_kortex.Dockerfile`: ROS 2 Jazzy with
  ros2_kortex's jazzy branch, what Kinova supports (chosen over Lyrical, the newest, for that;
  Lyrical builds by build args, but Kinova's kortex_bringup cannot configure its controllers
  there: its controller manager no longer passes its parameters file on). The driver is not on
  apt for Jazzy on any processor, so it is built from source. Built and smoke-tested on
  arm64 too: upstream's two CMake files fetch Kinova's C++
  library for x86-64 only, and `docker/ros2_kortex/patch_arch.py` swaps in Kinova's
  2.8.0 arm64 build. The choice is made before `project()`, where CMake's processor
  variables are still empty, so it asks `cmake_host_system_information(OS_PLATFORM)`.

Environment: `kortex_api` 2.8.0 (the newest 2.x; 3.x is for Link arms, no TCP transport, refused by `connect()`) pins protobuf ≤ 3.20: pure Python above 3.10.
Versions: the newest wherever nothing holds them back: `.venv` and `docker/kortex.Dockerfile` are Python
3.15; the ROS images are Jazzy's 3.12 (so `requires-python >= 3.12`, numpy >= 1.26). Tests: `.venv/bin/python -m pytest -q tests`. `connect()` time-limits the Kortex TCP connect (`connect_timeout_s`), which otherwise has none.

The Kortex backend, `serve`/`remote` and `place` have run on the lab's arm since 2026-11-24;
the bringup's touches and the `ros` backend have not. README "On the arm" lists what is checked and what is not;
dated notes in the code ("2026-11-30: ...") record what the arm showed: add one when the arm
teaches something.

The repository is public (github.com/christsourvel/gen3): nothing private in it. The arm's
calibration (`calibration/`) and captures stay git-ignored; passwords and keys come from the
environment (`GEN3_PASSWORD`, `GEMINI_API_KEY`).
