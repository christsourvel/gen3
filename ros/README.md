# MIGRATION TODO: the `ros` backend

`make_arm("ros")` (`gen3/ros.py`) drives the Gen3 through Kinova's ROS 2 driver
(ros2_kortex), its controllers and MoveIt 2, behind the same `Arm` interface as the
Kortex API backend. It lives on the `ros` branch, unmerged.

**State, 2026-11-28:** written, and every call that ros2_kortex's fake hardware can
answer passes against it (`tests/ros/run.sh`: 16 tests) on ROS 2 Jazzy with ros2_kortex's
jazzy branch, what Kinova supports, and on Lyrical with its main branch. **It has never
driven the real arm.** Main stays on the Kortex API backend until the list below is
worked through.

## Running it

```bash
docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .   # once, ~10 min
docker build -f docker/ros.Dockerfile -t gen3-ros .

# the robot side: driver, controllers, MoveIt's move_group
docker run --rm -it --network host gen3-ros \
  ros2 launch /opt/gen3/ros/arm.launch.py robot_ip:=192.168.1.10   # use_fake_hardware:=true: no arm

# the caller, anywhere on the same ROS network (same ROS_DOMAIN_ID)
python3 -c "from gen3 import make_arm
with make_arm('ros', speed=0.05) as arm: print(arm.status())"

# or over the socket, for callers without ROS
python3 -m gen3.serve --ros          # also: gen3.bringup --ros, gen3.capture --ros

# the tests: helpers (no ROS) and the backend against fake hardware
.venv/bin/python -m pytest -q tests/test_ros.py
docker run --rm -v "$PWD":/opt/gen3 gen3-ros bash /opt/gen3/tests/ros/run.sh
```

## How each call is done

| Call | Kortex API backend | ros backend |
|---|---|---|
| `reach`, `move_to`, `follow` | one Kortex action or waypoint list; the arm plans the straight line | MoveIt's Cartesian path (`compute_cartesian_path`), refused before moving if not all of it can be followed; run by `joint_trajectory_controller` |
| `speed`, `turn_speed_deg` | the arm's own limits | measured: the flange's pose at each trajectory point (`compute_fk`), the whole trajectory slowed until its fastest stretch is within both (`compute_cartesian_path` ignores `max_cartesian_speed`: the same timing at any value, MoveIt 2.12 on Jazzy and 2.15 on Lyrical) |
| `follow(blend=)` | the arm's blending radius | corners replaced by a curve within `blend` m before the path is solved |
| `move_joints`, `rest` | reach-joint-angles action | a quintic joint move at most `joint_speed_deg`, continuous joints the short way round |
| `home` | the arm's stored Home action | Kinova's factory Home angles (`home_deg`): the stored action is not readable through ROS |
| `send_twist` | Kortex twist command, base or tool frame | `twist_controller`; the driver sends tool-frame twists only, so a base-frame twist is re-expressed 50 times a second |
| `move_until_contact`, `tool_force` | the arm's wrench estimate | the same estimate, exported by the patched driver, on `/force_torque_sensor_broadcaster/wrench` |
| `joints_for`, `reachable` | the arm's inverse kinematics | MoveIt's (`compute_ik`, KDL), collisions not checked |
| gripper | Kortex gripper command | `robotiq_gripper_controller` (ParallelGripperCommand); 0..1 is the driver's 0..0.81 rad |
| `status`, `ready` | arm state, servoing mode, firmware, protection zones | from `fault_controller` and the active controller; `firmware` and `protection_zones` are None; low-level servoing under trajectories |
| `clear_faults` | ClearFaults | `fault_controller/reset_fault` |
| `camera_intrinsics` | the values the arm stores | a CameraInfo topic (ros2_kortex_vision's calibration files) |
| `camera_extrinsics` | the arm's stored values | not available |
| colour, depth streams, `camera_pose` | RTSP, flange pose + mount | the same (RTSP; flange pose from tf) |

What is changed from Kinova's setup, and why (each is commented where it is done):

- `docker/ros2_kortex/patch_driver.py`: the driver exports the arm's wrench estimate
  (`tcp_fts/force.*`, `tcp_fts/torque.*`), and stops counting single-level servoing
  (`ARMSTATE_SERVOING_READY`, the twist controller's mode) as a fault. Upstream, `write()`
  sends nothing while that count is non-zero, which as read leaves twists unsent.
- `ros/arm.launch.py` instead of Kinova's `kortex_bringup`: Kinova's controllers file names
  the 2F-85's gripper joint, so with the 2F-140 its gripper controller cannot start (this
  launch sets `finger_joint`); Kinova's MoveIt config is for the 2F-85, so its SRDF loses the
  2F-85's gripper group when the 2F-140 is on. Two more for Lyrical, harmless on Jazzy:
  each spawner is given the controllers file (`--param-file`; Lyrical's controller manager
  no longer passes its own on), and `enforce_command_limits` is off (Lyrical's command
  limiter takes a continuous joint's -pi and +pi as a whole turn apart and swept `joint_3`
  the long way round at full speed in testing; Home has it at 180 deg; Jazzy has no limiter).
- `tests/ros/run.sh` loads no pytest plugins: ROS's `launch_testing` plugin collects
  nothing from ordinary test modules (seen on Lyrical).

## Before trusting it on the arm

Safety first:

- [ ] **Protection zones and the arm's Cartesian limits are not in the loop** in low-level
      servoing: decide what replaces them (a MoveIt planning scene with the table and
      walls, checked before each motion; a workspace box in gen3).
- [ ] **A twist outlives its caller.** If the process dies mid-twist, `twist_controller`
      keeps sending the last twist (it has no timeout). Add a watchdog (a timeout in the
      controller, or a node that zeroes it) before using `send_twist` on the arm.
- [ ] **Crossing ±pi**: check on the arm that a continuous joint crossing ±pi moves the
      short way (the driver sends 0..360 deg). Must be rechecked on any move to Lyrical,
      whose command limiter got it wrong.
- [ ] **The network**: low-level servoing is 1 kHz over UDP. A Linux machine on a cable
      to the arm, not Docker Desktop on a Mac or Wi-Fi; watch for missed cycles and
      the arm faulting on a late command.

The patches and mappings:

- [ ] The single-level fault patch: `send_twist` and `move_until_contact` move the arm,
      and the gripper answers while a twist runs.
- [ ] The wrench: `/force_torque_sensor_broadcaster/wrench` against a read-only Kortex
      session's `tool_force()` at the same moment; the same numbers and frame.
- [ ] The tool frame of twists is `end_effector_link`'s orientation (a base-frame twist
      goes the right way).
- [ ] The 2F-140 on the driver's 0..0.81 rad (written for the 2F-85): `set_gripper(1.0)`
      closes fully, `set_gripper(0.0)` opens; recalibrate `holding_range`.
- [ ] The speed cap: the flange's measured speed stays within `speed` on long moves.
- [ ] `home_deg` against the arm's stored Home.
- [ ] `RosArm.status()` reports `ARMSTATE_SERVOING_LOW_LEVEL` / `LOW_LEVEL_SERVOING`: callers
      that check for the Kortex values must use `ready()` instead. `kinova_executor`'s
      pre-flight (`~/learn-BTs-from-video`, `bringup.py`) checks `ARMSTATE_SERVOING_READY`
      and `SINGLE_LEVEL_SERVOING` and refuses the ros backend until it does.

Missing pieces:

- [ ] Camera calibration: ros2_kortex_vision (`kinova_vision`) is not in the image; build it
      for Lyrical, or read the arm's stored values through a read-only Kortex session.
- [ ] A MoveIt configuration for the 2F-140 (Kinova ships the 2F-85's); with it,
      collision-aware planning, the reason to migrate at all.
- [ ] The viewer under this backend: it opens its own read-only Kortex session; under
      ROS it could read `/joint_states` and tf instead.
- [ ] Worth reporting upstream: Kinova's controllers file names the 2F-85's gripper joint
      whatever `gripper:=` says; on Lyrical `kortex_bringup` cannot configure its controllers
      (no `--param-file`), and the driver counts single-level servoing as a fault.
- [ ] Cosmetic: after a trajectory, rclpy sometimes prints "exception was never
      retrieved: cannot use Destroyable" at `close()` (a teardown race in its action client).
