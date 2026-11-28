"""The Gen3 through ROS 2: Kinova's ros2_kortex driver, its controllers, and MoveIt 2.

MIGRATION TODO: this backend is written and runs against ros2_kortex's fake hardware
(tests/ros/run.sh), but it has never driven the real arm. ros/README.md lists what
to check before trusting it.

Start the robot side first, in the gen3-ros image (docker/ros.Dockerfile):

    ros2 launch /opt/gen3/ros/arm.launch.py robot_ip:=192.168.1.10   # use_fake_hardware:=true without an arm

then, in any process on the same ROS network:

    with make_arm("ros") as arm:
        arm.move_to([0.45, 0.0, 0.10], yaw=0.0)

How each call maps (the Kortex backend's behaviour kept where ROS allows it):

    reach, move_to, follow   MoveIt's Cartesian path (compute_cartesian_path): straight lines,
                             the whole path solved before moving and refused if any of it is
                             out of reach, run by joint_trajectory_controller at ``speed``.
                             Like the Kortex backend, nothing avoids obstacles.
    move_joints, home, rest  a joint-space move straight to the angles (quintic, capped at
                             ``joint_speed_deg``), run by joint_trajectory_controller.
    send_twist               twist_controller (the driver switches the arm to single-level
                             servoing and sends Kortex twist commands).
    move_until_contact       a twist, watching the arm's own estimate of the force on the tool,
                             which the patched driver publishes (docker/ros2_kortex/patch_driver.py).
    joints_for, reachable    MoveIt's inverse kinematics (compute_ik), no collisions.
    set_gripper ...          robotiq_gripper_controller (ParallelGripperCommand).
    status, clear_faults     fault_controller and controller_manager.
    camera streams           the vision module's RTSP streams, as in the Kortex backend.
    camera_intrinsics        a CameraInfo topic (ros2_kortex_vision's), not the arm's stored values.

Under ros2_kortex the arm is in low-level servoing: the arm's own trajectory planner,
its Cartesian limits and protection zones are not in the loop; MoveIt and the joint
trajectory controller are. rclpy is imported only in connect(), so gen3 imports without ROS.
"""

import math
import os
import threading
import time
from typing import Optional, Sequence

import numpy as np

from gen3.arm import Arm, Cancelled
from gen3.kortex import REST_7DOF, _capped
from gen3.poses import (TCP_OFFSET, YAW_OFFSET_DEG, angles, flange_from_grip, grip_from_flange,
                        joint_degrees, rotation)

# Kinova's factory Home (the arm's stored "Home" action; the SRDF's "Home"), degrees.
HOME_7DOF_DEG = (0.0, 15.0, 180.0, 230.0, 0.0, 55.0, 90.0)
# ros2_kortex maps the gripper's 0..100 % to 0..0.81 rad of its joint (written for the
# 2F-85, used for the 2F-140 too: kortex_driver's readGripperPosition / sendGripperCommand).
GRIPPER_FULL_RAD = 0.81
# FollowJointTrajectory's error codes.
_TRAJECTORY_ERRORS = {-1: "INVALID_GOAL", -2: "INVALID_JOINTS", -3: "OLD_HEADER_TIMESTAMP",
                      -4: "PATH_TOLERANCE_VIOLATED", -5: "GOAL_TOLERANCE_VIOLATED"}


class RosArm(Arm):

    def __init__(self, ip: str = "192.168.1.10", base: Sequence[float] = (0.0, 0.0, 0.0),
                 tcp_offset: float = TCP_OFFSET, yaw_offset_deg: float = YAW_OFFSET_DEG,
                 speed: float = 0.10, turn_speed_deg: float = 30.0, joint_speed_deg: float = 30.0,
                 move_timeout_s: float = 30.0, holding_range: Sequence[float] = (0.05, 0.90),
                 gripper_timeout_s: float = 5.0, rest: Sequence[float] = REST_7DOF,
                 home_deg: Sequence[float] = HOME_7DOF_DEG, connect_timeout_s: float = 10.0,
                 namespace: str = "", group: str = "manipulator", base_frame: str = "base_link",
                 flange_frame: str = "end_effector_link",
                 joints: Sequence[str] = tuple(f"joint_{k}" for k in range(1, 8)),
                 continuous_joints: Sequence[str] = ("joint_1", "joint_3", "joint_5", "joint_7"),
                 gripper_joint: str = "finger_joint", gripper_full_rad: float = GRIPPER_FULL_RAD,
                 trajectory_controller: str = "joint_trajectory_controller",
                 twist_controller: str = "twist_controller",
                 gripper_controller: str = "robotiq_gripper_controller",
                 fault_controller: str = "fault_controller",
                 wrench_topic: str = "/force_torque_sensor_broadcaster/wrench",
                 camera_info_topics: Optional[dict] = None,
                 acceleration_scaling: float = 0.3):
        """The same motion options as gen3.kortex.KortexArm (``base``, ``tcp_offset``,
        ``speed``, ``turn_speed_deg``, ``joint_speed_deg``, ``holding_range``, ...), and
        the names of the ROS side, ros2_kortex's defaults for a 7-DOF Gen3 with a
        2F-140 (gripper_joint "finger_joint"; the 2F-85's is
        "robotiq_85_left_knuckle_joint"). ``ip`` is only for the camera streams.
        ``home_deg``: the joint angles home() goes to, Kinova's factory Home: the arm's
        own stored Home is not readable through ROS. ``acceleration_scaling``: of the
        joints' acceleration limits (MoveIt's joint_limits.yaml) on Cartesian moves."""
        self.ip = ip
        self.base = np.asarray(base, dtype=float)
        self.tcp_offset, self.yaw_offset_deg = tcp_offset, yaw_offset_deg
        self.speed, self.turn_speed_deg = speed, turn_speed_deg
        self.joint_speed_deg = joint_speed_deg
        self.move_timeout_s = move_timeout_s
        self.holding_range = tuple(holding_range)
        self.gripper_timeout_s = gripper_timeout_s
        self.rest_posture = list(rest)
        self.home_deg = list(home_deg)
        self.connect_timeout_s = connect_timeout_s
        self.namespace = namespace.rstrip("/")
        self.group, self.base_frame, self.flange_frame = group, base_frame, flange_frame
        self.joints = list(joints)
        self.continuous = [j in set(continuous_joints) for j in self.joints]
        self.gripper_joint, self.gripper_full_rad = gripper_joint, gripper_full_rad
        self.trajectory_controller, self.twist_controller = trajectory_controller, twist_controller
        self.gripper_controller, self.fault_controller = gripper_controller, fault_controller
        self.wrench_topic = wrench_topic
        self.camera_info_topics = camera_info_topics or {
            "color": "/camera/color/camera_info", "depth": "/camera/depth/camera_info"}
        self.acceleration_scaling = acceleration_scaling
        self.last_error = None
        self.node = None
        self._joint_state = {}          # name -> (position, velocity)
        self._joint_time = 0.0
        self._wrench = None             # (force, torque) as the arm estimates them
        self._fault = None              # True/False from fault_controller, None if none
        self._camera_info = {}
        self._goal = None               # the trajectory goal running now
        self._twist_stop = None         # set to end the twist thread
        self._twist_thread = None
        self._active = None             # the motion controller now active
        self._lock = threading.Lock()

    # ---- connection ---------------------------------------------------------
    def _name(self, name: str) -> str:
        return f"{self.namespace}/{name.lstrip('/')}" if self.namespace else f"/{name.lstrip('/')}"

    def connect(self, read_only: bool = False) -> "RosArm":
        """Join the ROS network, wait for the arm's joint states and the trajectory
        controller. Its own rclpy context and executor (in a thread), so it leaves a
        caller's rclpy alone. ``read_only`` is accepted as by the Kortex backend: nothing
        is switched on connect either way."""
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from control_msgs.action import FollowJointTrajectory, ParallelGripperCommand
        from controller_manager_msgs.srv import ListControllers, SwitchController
        from example_interfaces.msg import Bool
        from example_interfaces.srv import Trigger
        from geometry_msgs.msg import Twist, WrenchStamped
        from moveit_msgs.srv import GetCartesianPath, GetPositionFK, GetPositionIK
        from sensor_msgs.msg import JointState
        from tf2_ros import Buffer, TransformListener
        from trajectory_msgs.msg import JointTrajectory

        self._context = rclpy.Context()
        rclpy.init(context=self._context)
        node = rclpy.create_node(f"gen3_arm_{os.getpid()}_{id(self) % 10000}",
                                 context=self._context)
        group = ReentrantCallbackGroup()
        n = self._name
        node.create_subscription(JointState, n("joint_states"), self._on_joints, 10,
                                 callback_group=group)
        node.create_subscription(WrenchStamped, self.wrench_topic, self._on_wrench,
                                 qos_profile_sensor_data, callback_group=group)
        node.create_subscription(Bool, n(f"{self.fault_controller}/internal_fault"),
                                 self._on_fault, 1, callback_group=group)
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, node, spin_thread=False)
        self._trajectory = ActionClient(
            node, FollowJointTrajectory,
            n(f"{self.trajectory_controller}/follow_joint_trajectory"), callback_group=group)
        self._gripper = ActionClient(node, ParallelGripperCommand,
                                     n(f"{self.gripper_controller}/gripper_cmd"),
                                     callback_group=group)
        self._hold = node.create_publisher(JointTrajectory,
                                           n(f"{self.trajectory_controller}/joint_trajectory"), 1)
        self._twist = node.create_publisher(Twist, n(f"{self.twist_controller}/commands"), 1)
        self._ik = node.create_client(GetPositionIK, n("compute_ik"), callback_group=group)
        self._fk = node.create_client(GetPositionFK, n("compute_fk"), callback_group=group)
        self._cartesian = node.create_client(GetCartesianPath, n("compute_cartesian_path"),
                                             callback_group=group)
        self._switch = node.create_client(SwitchController,
                                          n("controller_manager/switch_controller"),
                                          callback_group=group)
        self._list = node.create_client(ListControllers, n("controller_manager/list_controllers"),
                                        callback_group=group)
        self._reset = node.create_client(Trigger, n(f"{self.fault_controller}/reset_fault"),
                                         callback_group=group)
        self._executor = MultiThreadedExecutor(num_threads=4, context=self._context)
        self._executor.add_node(node)
        self._spin = threading.Thread(target=self._executor.spin, daemon=True,
                                      name="gen3-ros-executor")
        self._spin.start()
        self.node = node

        deadline = time.monotonic() + self.connect_timeout_s
        while not all(j in self._joint_state for j in self.joints):
            if time.monotonic() > deadline:
                self.close()
                raise ConnectionError(
                    f"no joint states for {', '.join(self.joints)} on {n('joint_states')} within "
                    f"{self.connect_timeout_s} s. Is the robot side running (ros/arm.launch.py), "
                    "and is this process on its ROS network (same ROS_DOMAIN_ID)?")
            time.sleep(0.05)
        if not self._trajectory.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
            self.close()
            raise ConnectionError(f"no {self.trajectory_controller} action server: is the "
                                  "controller spawned?")
        self._active = self._active_motion_controller()
        return self

    def close(self) -> None:
        self._end_twist_thread()
        if self.node is None:
            return
        node, self.node = self.node, None
        try:
            # the executor and its thread first: nothing may run a callback on what is
            # destroyed next
            self._executor.shutdown(timeout_sec=2.0)
            self._spin.join(timeout=2.0)
            self._tf_listener.unregister()
            node.destroy_node()
        finally:
            try:
                self._context.try_shutdown()
            except Exception:
                pass

    # ---- callbacks (the executor's threads) -------------------------------------
    def _on_joints(self, msg) -> None:
        velocities = list(msg.velocity) + [0.0] * (len(msg.name) - len(msg.velocity))
        with self._lock:
            for name, q, v in zip(msg.name, msg.position, velocities):
                self._joint_state[name] = (float(q), float(v))
            self._joint_time = time.monotonic()

    def _on_wrench(self, msg) -> None:
        f, t = msg.wrench.force, msg.wrench.torque
        self._wrench = (np.array([f.x, f.y, f.z], dtype=float),
                        np.array([t.x, t.y, t.z], dtype=float))

    def _on_fault(self, msg) -> None:
        self._fault = bool(msg.data)

    # ---- waiting on ROS -----------------------------------------------------------
    @staticmethod
    def _wait(future, timeout_s: float, cancel=None) -> str:
        """'done', 'timeout' or 'cancelled'."""
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        deadline = time.monotonic() + timeout_s
        while not done.wait(0.02):
            if cancel is not None and cancel.is_set():
                return "cancelled"
            if time.monotonic() > deadline:
                return "timeout"
        return "done"

    def _call(self, client, request, timeout_s: float = 5.0):
        """A service's response, or None (why: last_error)."""
        if not client.wait_for_service(timeout_sec=timeout_s):
            self.last_error = f"no {client.srv_name} service (is it running?)"
            return None
        future = client.call_async(request)
        if self._wait(future, timeout_s) != "done":
            self.last_error = f"{client.srv_name} did not answer within {timeout_s} s"
            return None
        return future.result()

    def _need_node(self) -> None:
        if self.node is None:
            raise RuntimeError("not connected: call connect() or use the arm as a context manager")

    # ---- controllers ----------------------------------------------------------------
    def _controller_states(self) -> dict:
        from controller_manager_msgs.srv import ListControllers
        response = self._call(self._list, ListControllers.Request(), 2.0)
        return {} if response is None else {c.name: c.state for c in response.controller}

    def _active_motion_controller(self) -> Optional[str]:
        states = self._controller_states()
        for name in (self.trajectory_controller, self.twist_controller):
            if states.get(name) == "active":
                return name
        return None

    def _use(self, name: str) -> bool:
        """Make ``name`` the active one of the two motion controllers (they cannot run
        together: the driver drives the arm in low-level servoing for the one, single-level
        for the other)."""
        if self._active == name:
            return True
        from builtin_interfaces.msg import Duration
        from controller_manager_msgs.srv import SwitchController
        if self._active == self.twist_controller:
            self._halt_twist()
        states = self._controller_states()
        other = self.twist_controller if name == self.trajectory_controller else self.trajectory_controller
        request = SwitchController.Request()
        request.activate_controllers = [name]
        request.deactivate_controllers = [other] if states.get(other) == "active" else []
        # all or nothing: a twist controller that cannot start (fake hardware has no
        # twist interfaces) must not leave the arm with no controller at all
        request.strictness = SwitchController.Request.STRICT
        request.timeout = Duration(sec=3)
        self.last_error = None
        response = self._call(self._switch, request, 5.0)
        if response is None or not response.ok:
            self.last_error = self.last_error or f"refused: could not switch to {name}"
            self._active = self._active_motion_controller()
            return False
        self._active = name
        return True

    def _halt_twist(self) -> None:
        """End the twist thread and send a zero twist: the arm keeps the last twist
        it was given until told otherwise."""
        from geometry_msgs.msg import Twist
        self._end_twist_thread()
        self._twist.publish(Twist())
        time.sleep(0.05)              # a few controller cycles, so the zero reaches the arm

    # ---- motion -------------------------------------------------------------
    def _flange(self, pose) -> list:
        local = [*(np.asarray(pose[:3], dtype=float) - self.base), *pose[3:6]]
        return [float(v) for v in flange_from_grip(local, self.tcp_offset)]

    def reach(self, pose, cancel=None) -> bool:
        return self._cartesian_move([pose], cancel)

    def follow(self, poses, blend: float = 0.0, cancel=None) -> bool:
        """The grip point through each pose in turn as one trajectory: straight lines at
        ``speed``. ``blend`` (m) rounds each corner between the first and last pose off
        on a curve within that distance (positions; the orientation is the corner's).
        The whole path is solved first: False, unmoved, if any of it is out of reach."""
        poses = [list(p) for p in poses]
        if not poses:
            return True
        return self._cartesian_move(blend_corners(poses, blend), cancel)

    def _cartesian_move(self, poses, cancel) -> bool:
        self._need_node()
        self.last_error = None
        trajectory = self._cartesian_trajectory(poses)
        if trajectory is None:
            return False
        return self._run(trajectory, cancel, duration_of(trajectory) + self.move_timeout_s)

    def _cartesian_trajectory(self, poses):
        """MoveIt's straight-line path through the grip poses, timed at ``speed`` and at
        most ``turn_speed_deg`` on average, or None (why: last_error)."""
        from moveit_msgs.msg import MoveItErrorCodes
        from moveit_msgs.srv import GetCartesianPath
        flanges = [self._flange(p) for p in poses]
        request = GetCartesianPath.Request()
        request.header.frame_id = self.base_frame
        request.header.stamp = self.node.get_clock().now().to_msg()
        request.start_state.is_diff = True
        request.group_name, request.link_name = self.group, self.flange_frame
        request.waypoints = [pose_message(f) for f in flanges]
        request.max_step = 0.005                 # m between the path's IK solutions
        request.jump_threshold = 0.0
        request.revolute_jump_threshold = 0.5    # rad in one step: an IK branch flip, refused
        request.prismatic_jump_threshold = 0.0
        request.avoid_collisions = False         # as the Kortex backend: no obstacle model
        request.max_velocity_scaling_factor = 1.0
        request.max_acceleration_scaling_factor = float(self.acceleration_scaling)
        # max_cartesian_speed is asked for too, but compute_cartesian_path ignores it (the
        # same timing at any value; MoveIt 2.12 on Jazzy and 2.15 on Lyrical): _cap_speeds
        # measures the path and slows it down itself.
        request.cartesian_speed_limited_link = self.flange_frame
        request.max_cartesian_speed = float(self.speed)
        response = self._call(self._cartesian, request, 10.0)
        if response is None:
            return None
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.last_error = f"refused: MoveIt error {response.error_code.val} planning the path"
            return None
        if response.fraction < 1.0 - 1e-6:
            self.last_error = (f"refused: only {100 * response.fraction:.0f}% of the straight-line "
                               "path can be followed (out of reach, a joint limit or a singularity)")
            return None
        trajectory = response.solution.joint_trajectory
        if not self._cap_speeds(trajectory):
            return None
        return trajectory

    def _cap_speeds(self, trajectory) -> bool:
        """Slow the trajectory down, the same path, until the flange's fastest stretch
        between two of its points is within ``speed`` (m/s) and ``turn_speed_deg``:
        the flange's pose at each point from MoveIt's forward kinematics (compute_fk).
        False if those cannot be had (last_error)."""
        from moveit_msgs.msg import MoveItErrorCodes
        from moveit_msgs.srv import GetPositionFK
        poses, times = [], []
        for point in trajectory.points:
            request = GetPositionFK.Request()
            request.header.frame_id = self.base_frame
            request.fk_link_names = [self.flange_frame]
            request.robot_state.joint_state.name = list(trajectory.joint_names)
            request.robot_state.joint_state.position = list(point.positions)
            response = self._call(self._fk, request, 5.0)
            if response is None or response.error_code.val != MoveItErrorCodes.SUCCESS:
                self.last_error = self.last_error or "refused: no forward kinematics for the path"
                return False
            pose = response.pose_stamped[0].pose
            m = matrix_from_quaternion([pose.orientation.x, pose.orientation.y,
                                        pose.orientation.z, pose.orientation.w])
            poses.append([pose.position.x, pose.position.y, pose.position.z, *angles(m)])
            times.append(point.time_from_start.sec + point.time_from_start.nanosec * 1e-9)
        factor = speed_factor(poses, times, self.speed, self.turn_speed_deg)
        if factor > 1.0:
            stretch(trajectory, factor)
        return True

    def move_joints(self, degrees, cancel=None) -> bool:
        """Straight to the joint angles (degrees, any turn: 0..360 as the Kortex API
        takes them, or -180..180), the continuous joints the short way round."""
        self._need_node()
        self.last_error = None
        if len(degrees) != len(self.joints):
            self.last_error = (f"refused: {len(degrees)} joint angles for an arm with "
                               f"{len(self.joints)} joints")
            return False
        now = [self._joint_state[j][0] for j in self.joints]
        goal = joint_targets(degrees, now, self.continuous)
        duration = joint_move_duration(now, goal, math.radians(self.joint_speed_deg))
        return self._run(joint_trajectory(self.joints, now, goal, duration), cancel,
                         duration + self.move_timeout_s)

    def home(self, cancel=None) -> bool:
        """``home_deg``: Kinova's factory Home unless given (the arm's stored Home
        action is not readable through ROS)."""
        return self.move_joints(self.home_deg, cancel)

    def rest(self, cancel=None) -> bool:
        """The rest posture (folded); home() if it has not the arm's number of joints."""
        if len(self.rest_posture) != len(self.joints):
            return self.home(cancel)
        return self.move_joints(joint_degrees(self.rest_posture), cancel)

    def _run(self, trajectory, cancel, timeout_s: float) -> bool:
        """Run a joint trajectory on the trajectory controller and wait for its end."""
        from action_msgs.msg import GoalStatus
        from control_msgs.action import FollowJointTrajectory
        self._end_twist_thread()
        if not self._use(self.trajectory_controller):
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        sent = self._trajectory.send_goal_async(goal)
        if self._wait(sent, 5.0) != "done":
            self.last_error = f"{self.trajectory_controller} did not answer"
            return False
        handle = sent.result()
        if not handle.accepted:
            self.last_error = f"refused: {self.trajectory_controller} rejected the trajectory"
            return False
        self._goal = handle
        try:
            result = handle.get_result_async()
            how = self._wait(result, timeout_s, cancel)
            if how == "cancelled":
                self.stop()
                raise Cancelled()
            if how == "timeout":
                self.stop()
                self.last_error = f"timed out after {timeout_s:.1f} s"
                return False
        finally:
            self._goal = None
        outcome = result.result()
        code = outcome.result.error_code
        if outcome.status == GoalStatus.STATUS_SUCCEEDED and code == 0:
            return True
        self.last_error = "aborted: " + (_TRAJECTORY_ERRORS.get(code, f"status {outcome.status}")
                                         + (f" ({outcome.result.error_string})"
                                            if outcome.result.error_string else ""))
        return False

    def stop(self) -> None:
        """Stop now: cancel the running trajectory and hold where the arm is; end a twist
        (zero twist, back to the trajectory controller)."""
        if self.node is None:
            return
        from trajectory_msgs.msg import JointTrajectory
        twisting = self._end_twist_thread()
        if twisting or self._active == self.twist_controller:
            self._halt_twist()
            self._use(self.trajectory_controller)
        handle = self._goal
        if handle is not None:
            handle.cancel_goal_async()
        hold = JointTrajectory()          # an empty trajectory: hold the present position
        hold.joint_names = list(self.joints)
        self._hold.publish(hold)

    # ---- velocity -------------------------------------------------------------
    def send_twist(self, linear, angular=(0.0, 0.0, 0.0), frame: str = "base") -> bool:
        """Move at a velocity until stop() or the next twist: ``linear`` (m/s) and
        ``angular`` (deg/s), along the base frame's axes or the tool frame's with
        frame="tool", scaled down to ``speed`` and ``turn_speed_deg``. Returns at once:
        True if the twist controller took it. The driver sends twists in the tool frame
        only, so a base-frame twist is re-expressed in it 50 times a second while it
        lasts. The driver passes the numbers to the arm unchanged: deg/s, not ROS's rad/s."""
        self._need_node()
        if frame not in ("base", "tool"):
            raise ValueError(f"frame must be 'base' or 'tool', not {frame!r}")
        self.last_error = None
        v = np.asarray(_capped(linear, self.speed))
        w = np.asarray(_capped(angular, self.turn_speed_deg))
        self._end_twist_thread()
        handle = self._goal
        if handle is not None:
            handle.cancel_goal_async()
        if not self._use(self.twist_controller):
            return False
        stop = threading.Event()

        def publish():
            from geometry_msgs.msg import Twist
            while not stop.is_set():
                try:
                    r = rotation(self._flange_pose()[3:]) if frame == "base" else np.eye(3)
                except Exception:
                    r = None              # no transform yet: send nothing rather than guess
                if r is not None:
                    tv, tw = r.T @ v, r.T @ w
                    message = Twist()
                    message.linear.x, message.linear.y, message.linear.z = (float(x) for x in tv)
                    message.angular.x, message.angular.y, message.angular.z = (float(x) for x in tw)
                    self._twist.publish(message)
                stop.wait(0.02)

        self._twist_stop = stop
        self._twist_thread = threading.Thread(target=publish, daemon=True, name="gen3-ros-twist")
        self._twist_thread.start()
        return True

    def _end_twist_thread(self) -> bool:
        """End the twist thread if one runs: True if it did."""
        stop, thread = self._twist_stop, self._twist_thread
        self._twist_stop = self._twist_thread = None
        if stop is None:
            return False
        stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        return True

    def move_until_contact(self, direction, force: float = 8.0, max_distance: float = 0.10,
                           speed: float = 0.02, cancel=None) -> bool:
        """As the Kortex backend: a straight line along ``direction`` (caller's frame) at
        ``speed`` until the arm's estimate of the force on the tool has changed by
        ``force`` N. Needs the patched driver's wrench topic (``wrench_topic``)."""
        self._need_node()
        d = np.asarray(direction, dtype=float)
        if np.linalg.norm(d) == 0:
            raise ValueError("direction is zero")
        if self._wrench is None:
            self.last_error = (f"no force estimate on {self.wrench_topic}: the patched driver "
                               "and force_torque_sensor_broadcaster publish it (ros/arm.launch.py)")
            return False
        v = min(float(speed), float(self.speed))
        start_point, start_force = self._flange_point(), self._wrench[0].copy()
        if not self.send_twist(d / np.linalg.norm(d) * v):
            return False
        deadline = time.monotonic() + 2 * max_distance / v + 2.0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                if np.linalg.norm(self._wrench[0] - start_force) >= force:
                    return True
                if np.linalg.norm(self._flange_point() - start_point) >= max_distance:
                    self.last_error = f"no contact within {max_distance} m"
                    return False
                if time.monotonic() > deadline:
                    self.last_error = "no contact before the time limit"
                    return False
                time.sleep(0.01)
        finally:
            self.stop()

    # ---- reachability ---------------------------------------------------------
    def joints_for(self, pose) -> Optional[list]:
        """Joint angles (deg, 0..360) that put the grip point at ``pose``: MoveIt's
        inverse kinematics from the present angles, collisions not checked. None if
        there are none (why: last_error)."""
        self._need_node()
        from builtin_interfaces.msg import Duration
        from moveit_msgs.msg import MoveItErrorCodes
        from moveit_msgs.srv import GetPositionIK
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name, ik.ik_link_name, ik.avoid_collisions = self.group, self.flange_frame, False
        ik.robot_state.joint_state.name = list(self.joints)
        ik.robot_state.joint_state.position = [self._joint_state[j][0] for j in self.joints]
        ik.pose_stamped.header.frame_id = self.base_frame
        ik.pose_stamped.pose = pose_message(self._flange(pose))
        ik.timeout = Duration(nanosec=200_000_000)
        response = self._call(self._ik, request, 5.0)
        if response is None:
            return None
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.last_error = f"no inverse kinematics solution (MoveIt error {response.error_code.val})"
            return None
        solved = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
        return joint_degrees([solved[j] for j in self.joints])

    # ---- gripper ------------------------------------------------------------
    def set_gripper(self, position: float, cancel=None) -> bool:
        """0 (open) .. 1 (closed); waits until the controller reports the fingers there or
        stalled on something."""
        self._need_node()
        from action_msgs.msg import GoalStatus
        from control_msgs.action import ParallelGripperCommand
        self.last_error = None
        goal = ParallelGripperCommand.Goal()
        goal.command.name = [self.gripper_joint]
        goal.command.position = [float(np.clip(position, 0.0, 1.0)) * self.gripper_full_rad]
        if not self._gripper.wait_for_server(timeout_sec=2.0):
            self.last_error = f"no {self.gripper_controller} action server"
            return False
        sent = self._gripper.send_goal_async(goal)
        if self._wait(sent, 5.0) != "done" or not sent.result().accepted:
            self.last_error = f"refused: {self.gripper_controller} did not take the command"
            return False
        handle = sent.result()
        result = handle.get_result_async()
        how = self._wait(result, self.gripper_timeout_s, cancel)
        if how != "done":
            handle.cancel_goal_async()
            if how == "cancelled":
                raise Cancelled()
            self.last_error = f"the fingers still moved after {self.gripper_timeout_s} s"
            return False
        if result.result().status == GoalStatus.STATUS_SUCCEEDED:
            return True
        self.last_error = f"aborted: gripper goal status {result.result().status}"
        return False

    def gripper_position(self) -> Optional[float]:
        state = self._joint_state.get(self.gripper_joint)
        return None if state is None else float(state[0]) / self.gripper_full_rad

    def holding(self) -> bool:
        position = self.gripper_position()
        low, high = self.holding_range
        return position is not None and low < position < high

    # ---- state ----------------------------------------------------------------
    def status(self) -> dict:
        """As the Kortex backend's, from what ROS shows: arm_state from fault_controller
        (ARMSTATE_IN_FAULT) and the active controller (ARMSTATE_SERVOING_LOW_LEVEL under
        the trajectory controller, ARMSTATE_SERVOING_READY under the twist controller);
        firmware and protection zones are not readable through ros2_kortex (None).
        Also "controllers": each controller's state."""
        self._need_node()
        controllers = self._controller_states()
        if self._active not in controllers or controllers.get(self._active) != "active":
            self._active = self._active_motion_controller()
        if self._fault:
            arm_state = "ARMSTATE_IN_FAULT"
        elif self._active == self.trajectory_controller:
            arm_state = "ARMSTATE_SERVOING_LOW_LEVEL"
        elif self._active == self.twist_controller:
            arm_state = "ARMSTATE_SERVOING_READY"
        else:
            arm_state = "ARMSTATE_UNKNOWN"
        servoing = {self.trajectory_controller: "LOW_LEVEL_SERVOING",
                    self.twist_controller: "SINGLE_LEVEL_SERVOING"}.get(self._active)
        return {"arm_state": arm_state, "servoing": servoing, "firmware": None,
                "api": f"ros2_kortex (ROS 2 {os.environ.get('ROS_DISTRO', '?')})",
                "protection_zones": None, "tool_pose": self.tool_pose(),
                "gripper": self.gripper_position(), "controllers": controllers}

    def ready(self) -> bool:
        """Not in fault, joint states coming in, a motion controller active."""
        s = self.status()
        return (s["arm_state"] in ("ARMSTATE_SERVOING_LOW_LEVEL", "ARMSTATE_SERVOING_READY")
                and time.monotonic() - self._joint_time < 1.0)

    def clear_faults(self) -> None:
        """fault_controller's reset_fault (absent on fake hardware: last_error says so)."""
        self._need_node()
        from example_interfaces.srv import Trigger
        response = self._call(self._reset, Trigger.Request(), 5.0)
        if response is not None and not response.success:
            self.last_error = f"faults not cleared: {response.message}"

    def joint_positions(self) -> list:
        """Each joint's angle, degrees (0..360, as the Kortex backend reports them)."""
        return joint_degrees([self._joint_state[j][0] for j in self.joints])

    def _flange_matrix(self) -> np.ndarray:
        """The flange in the arm's base frame (4x4), from tf."""
        from rclpy.duration import Duration
        from rclpy.time import Time
        t = self._tf.lookup_transform(self.base_frame, self.flange_frame, Time(),
                                      timeout=Duration(seconds=1.0)).transform
        m = np.eye(4)
        m[:3, :3] = matrix_from_quaternion([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
        m[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        return m

    def _flange_pose(self) -> list:
        m = self._flange_matrix()
        return [*m[:3, 3].tolist(), *angles(m[:3, :3])]

    def _flange_point(self) -> np.ndarray:
        return self._flange_matrix()[:3, 3]

    def tool_pose(self) -> list:
        self._need_node()
        grip = grip_from_flange(self._flange_pose(), self.tcp_offset)
        return [*(np.asarray(grip[:3]) + self.base).tolist(), *grip[3:]]

    def tool_force(self) -> np.ndarray:
        """The arm's own estimate (the same numbers as the Kortex API's
        tool_external_wrench_force_*), from the patched driver."""
        if self._wrench is None:
            raise RuntimeError(f"no force estimate on {self.wrench_topic} (patched driver and "
                               "force_torque_sensor_broadcaster: ros/arm.launch.py, real arm only)")
        return self._wrench[0].copy()

    # ---- vision module ----------------------------------------------------------
    def camera_pose(self, sensor: str = "color") -> np.ndarray:
        from gen3.camera import mount_matrix
        flange = self._flange_matrix()
        flange[:3, 3] += self.base
        return flange @ mount_matrix(sensor)

    def camera_intrinsics(self, sensor: str = "color") -> dict:
        """From the CameraInfo topic (``camera_info_topics``) that ros2_kortex_vision
        publishes: its calibration files, not the values the arm stores (the Kortex
        backend reads those). Same keys as the Kortex backend's."""
        self._need_node()
        if sensor not in self.camera_info_topics:
            raise ValueError(f"sensor must be one of {sorted(self.camera_info_topics)}, not {sensor!r}")
        if sensor not in self._camera_info:
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CameraInfo
            got = threading.Event()

            def on_info(msg):
                self._camera_info[sensor] = msg
                got.set()

            subscription = self.node.create_subscription(
                CameraInfo, self.camera_info_topics[sensor], on_info, qos_profile_sensor_data)
            try:
                if not got.wait(3.0):
                    raise RuntimeError(f"no CameraInfo on {self.camera_info_topics[sensor]} within "
                                       "3 s: is ros2_kortex_vision (kinova_vision) running?")
            finally:
                self.node.destroy_subscription(subscription)
        return intrinsics_from_camera_info(self._camera_info[sensor])

    def camera_extrinsics(self) -> dict:
        raise NotImplementedError("the vision module's depth-colour calibration is read through "
                                  "the Kortex API only (make_arm('kortex'))")

    def color_stream(self, tcp: bool = True):
        from gen3.camera import ColorStream
        return ColorStream(self.ip, tcp=tcp)

    def depth_stream(self, tcp: bool = True):
        from gen3.camera import DepthStream
        try:
            k = self.camera_intrinsics("depth")
            size = (k["width"], k["height"]) if k["width"] else (480, 270)
        except Exception:
            size = (480, 270)
        return DepthStream(self.ip, *size, tcp=tcp)


# ---- pure helpers (no ROS; tests/test_ros.py) -------------------------------------
def quaternion_from_matrix(r) -> list:
    """[x, y, z, w] of a rotation matrix."""
    r = np.asarray(r, dtype=float)
    t = np.trace(r)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0, 0.0, 0.0, (r[k, j] - r[j, k]) / s]
        q[i], q[j], q[k] = s / 4, (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
    q = np.asarray(q)
    return (q / np.linalg.norm(q)).tolist()


def matrix_from_quaternion(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_message(pose):
    """A geometry_msgs Pose of [x, y, z, theta_x, theta_y, theta_z] (m, deg)."""
    from geometry_msgs.msg import Pose
    message = Pose()
    message.position.x, message.position.y, message.position.z = (float(v) for v in pose[:3])
    (message.orientation.x, message.orientation.y, message.orientation.z,
     message.orientation.w) = quaternion_from_matrix(rotation(pose[3:6]))
    return message


def turn_deg(a, b) -> float:
    """The angle (deg) between the orientations of two poses."""
    r = rotation(a[3:6]).T @ rotation(b[3:6])
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))


def speed_factor(poses, times, speed: float, turn_speed_deg: float) -> float:
    """How many times slower a path must run so that between no two of its consecutive
    points (``poses`` at ``times``) the flange goes faster than ``speed`` (m/s) or turns
    faster than ``turn_speed_deg`` (deg/s). 1 if it is slow enough already."""
    factor = 1.0
    for a, b, ta, tb in zip(poses, poses[1:], times, times[1:]):
        dt = tb - ta
        if dt <= 0:
            continue
        if speed > 0:
            factor = max(factor, np.linalg.norm(np.subtract(b[:3], a[:3])) / dt / speed)
        if turn_speed_deg > 0:
            factor = max(factor, turn_deg(a, b) / dt / turn_speed_deg)
    return factor


def blend_corners(poses, blend: float, samples: int = 9) -> list:
    """The poses with each corner between the first and last rounded off: from
    ``blend`` m before the corner to ``blend`` m after it (less if a leg is shorter than
    twice that) on a quadratic Bezier curve, at the corner's orientation."""
    poses = [list(p) for p in poses]
    if blend <= 0 or len(poses) < 3:
        return poses
    out = [poses[0]]
    for k in range(1, len(poses) - 1):
        a, p, b = (np.asarray(q[:3], dtype=float) for q in poses[k - 1:k + 2])
        into, out_of = p - a, b - p
        n_in, n_out = np.linalg.norm(into), np.linalg.norm(out_of)
        r = min(blend, n_in / 2, n_out / 2)
        if r <= 1e-9:
            out.append(poses[k])
            continue
        s, e = p - into / n_in * r, p + out_of / n_out * r
        for t in np.linspace(0.0, 1.0, samples):
            q = (1 - t) ** 2 * s + 2 * (1 - t) * t * p + t ** 2 * e
            out.append([*q.tolist(), *poses[k][3:6]])
    out.append(poses[-1])
    return out


def joint_targets(degrees, now_rad, continuous) -> list:
    """Target angles (rad) for joint angles in degrees: a continuous joint's the turn
    nearest its present angle, a limited joint's in [-pi, pi)."""
    out = []
    for value, now, endless in zip(degrees, now_rad, continuous):
        q = (math.radians(value) + math.pi) % (2 * math.pi) - math.pi
        if endless:
            q += 2 * math.pi * round((now - q) / (2 * math.pi))
        out.append(q)
    return out


def joint_move_duration(start, goal, speed_rad: float, least: float = 0.5) -> float:
    """The time for a quintic move whose fastest joint peaks at ``speed_rad`` (rad/s):
    a quintic's peak speed is 15/8 of its mean."""
    largest = max((abs(g - s) for s, g in zip(start, goal)), default=0.0)
    return max(least, 1.875 * largest / speed_rad)


def joint_trajectory(names, start, goal, duration: float):
    """A trajectory_msgs JointTrajectory from ``start`` to ``goal`` (rad) in ``duration``
    s, at rest at both ends (the controller makes it quintic)."""
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    trajectory = JointTrajectory()
    trajectory.joint_names = list(names)
    for t, q in ((0.0, start), (duration, goal)):
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in q]
        point.velocities = [0.0] * len(q)
        point.accelerations = [0.0] * len(q)
        point.time_from_start = _duration(t)
        trajectory.points.append(point)
    return trajectory


def _duration(seconds: float):
    from builtin_interfaces.msg import Duration
    whole = int(seconds)
    return Duration(sec=whole, nanosec=int(round((seconds - whole) * 1e9)) % 1_000_000_000)


def duration_of(trajectory) -> float:
    if not trajectory.points:
        return 0.0
    t = trajectory.points[-1].time_from_start
    return t.sec + t.nanosec * 1e-9


def stretch(trajectory, factor: float) -> None:
    """Slow a trajectory down by ``factor`` (> 1): times times it, velocities divided
    by it, accelerations by its square. The same path."""
    for point in trajectory.points:
        t = point.time_from_start
        point.time_from_start = _duration((t.sec + t.nanosec * 1e-9) * factor)
        point.velocities = [v / factor for v in point.velocities]
        point.accelerations = [a / factor ** 2 for a in point.accelerations]


def intrinsics_from_camera_info(info) -> dict:
    """gen3's intrinsics dict from a sensor_msgs CameraInfo (plumb_bob: k1 k2 p1 p2 k3)."""
    d = list(info.d) + [0.0] * (5 - len(info.d))
    return {"width": int(info.width) or None, "height": int(info.height) or None,
            "fx": float(info.k[0]), "fy": float(info.k[4]),
            "cx": float(info.k[2]), "cy": float(info.k[5]),
            "distortion": [float(v) for v in d[:5]]}
