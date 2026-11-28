#!/usr/bin/env python3
"""Publish what the Gen3 is doing, for Foxglove (or RViz 2): joint states and the
vision module's colour stream. Read-only: a second Kortex session that never sends
a command or changes the servoing mode, so it runs next to whatever drives the arm
(gen3's Kortex backend, an executor) without disturbing it.

    --source arm      the real arm at --ip (default)
    --source fake     no arm: the joints sweep and a test picture stands in for the
                      camera, to try the viewer and Foxglove before lab day
    --source standin  gen3's Kortex stand-in, to test this code path with no arm

Topics:
    /joint_states                          sensor_msgs/JointState (rad), --hz
    /camera/color/image_raw/compressed     sensor_msgs/CompressedImage (JPEG), --camera-hz

robot_state_publisher turns /joint_states into /tf with the Gen3 model
(viewer.launch.py), and foxglove_bridge serves everything on port 8765.
"""

import argparse
import math
import os
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, JointState

ARM_JOINTS = [f"joint_{i}" for i in range(1, 8)]   # up to 7: msg.name takes as many as the arm has
GRIPPER_JOINT = "finger_joint"
GRIPPER_CLOSED_RAD = 0.7   # the joint's upper limit in robotiq_description's 2F-140 (the lab's)


def wrap(rad):
    """Into (-pi, pi]: the arm reports 0..360 degrees, the model's limits are signed."""
    return math.atan2(math.sin(rad), math.cos(rad))


class FakeArm:
    """Joints sweeping gently around a folded pose, the gripper opening and closing."""

    REST = [0.0, -0.34906585, 3.14159265, -2.54818071, 0.0, -0.87266463, 1.57079633]   # rad, gen3's REST_7DOF

    def __init__(self):
        self.t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self.t0
        joints = [q + 0.5 * math.sin(0.4 * t + i) for i, q in enumerate(self.REST)]
        return [math.degrees(q) for q in joints], 0.5 + 0.5 * math.sin(0.7 * t)


class RealArm:
    """Connects when it can: the viewer starts before the arm is on (or reachable),
    retries every RETRY_S, and reconnects if the arm drops out. Until then it
    publishes nothing, rather than a pose the arm is not in."""

    RETRY_S = 3.0

    def __init__(self, ip, log):
        self.ip, self.log = ip, log
        self.arm, self.next_try, self.waiting_logged = None, 0.0, False

    def _connect(self):
        from gen3 import make_arm
        now = time.monotonic()
        if now < self.next_try:
            raise ConnectionError("waiting to retry")
        self.next_try = now + self.RETRY_S
        try:
            self.arm = make_arm("kortex", ip=self.ip, connect_timeout_s=2.0).connect(read_only=True)
        except ConnectionError as e:
            if not self.waiting_logged:
                self.log(f"waiting for the arm at {self.ip} (retrying every {self.RETRY_S:.0f} s): {e}")
                self.waiting_logged = True
            raise
        self.log(f"connected to the arm at {self.ip} (read-only)")
        self.waiting_logged = False

    def read(self):
        if self.arm is None:
            self._connect()
        try:
            return self.arm.joint_positions(), self.arm.gripper_position()
        except Exception:
            self.close()   # dropped: connect again on a later reading
            raise

    def close(self):
        if self.arm is not None:
            try:
                self.arm.close()
            except Exception:
                pass
            self.arm = None


class Camera:
    """The latest frame of a stream, read in a thread; JPEG bytes on request."""

    def __init__(self, url=None, fake=False):
        import cv2
        self.cv2, self.url, self.fake = cv2, url, fake
        self.frame, self.lock, self.alive = None, threading.Lock(), True
        if not fake:
            # RTP over TCP: UDP back through Docker's NAT often does not arrive
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while self.alive:
            capture = self.cv2.VideoCapture(self.url, self.cv2.CAP_FFMPEG)
            while self.alive and capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                with self.lock:
                    self.frame = frame
            capture.release()
            time.sleep(2.0)   # the stream dropped or never opened: try again

    def jpeg(self):
        cv2 = self.cv2
        if self.fake:
            import numpy as np
            frame = np.zeros((360, 640, 3), np.uint8)
            frame[:, :, 1] = np.linspace(40, 160, 640, dtype=np.uint8)[None, :]
            cv2.putText(frame, "gen3 viewer: fake camera", (30, 170), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
            cv2.putText(frame, time.strftime("%H:%M:%S"), (30, 220), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
        else:
            with self.lock:
                frame = None if self.frame is None else self.frame.copy()
            if frame is None:
                return None
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return data.tobytes() if ok else None


class Viewer(Node):

    def __init__(self, arm, camera, hz, camera_hz):
        super().__init__("gen3_viewer")
        self.arm, self.camera = arm, camera
        self.joints = self.create_publisher(JointState, "joint_states", 10)
        self.images = self.create_publisher(CompressedImage, "camera/color/image_raw/compressed", 1)
        self.create_timer(1.0 / hz, self.publish_joints)
        if camera is not None:
            self.create_timer(1.0 / camera_hz, self.publish_image)
        self.failures = 0

    def publish_joints(self):
        try:
            degrees, gripper = self.arm.read()
        except ConnectionError:
            return   # not connected yet: RealArm logs that itself
        except Exception as e:  # a dropped reading should not end the viewer
            self.failures += 1
            if self.failures in (1, 10, 100):
                self.get_logger().warn(f"no reading from the arm: {e}")
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ARM_JOINTS[:len(degrees)] + [GRIPPER_JOINT]
        msg.position = [wrap(math.radians(d)) for d in degrees] + \
            [GRIPPER_CLOSED_RAD * min(1.0, max(0.0, gripper or 0.0))]
        self.joints.publish(msg)

    def publish_image(self):
        data = self.camera.jpeg()
        if data is None:
            return
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera_color_frame"
        msg.format = "jpeg"
        msg.data = data
        self.images.publish(msg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["arm", "fake", "standin"], default="arm")
    p.add_argument("--ip", default="192.168.1.10")
    p.add_argument("--hz", type=float, default=30.0)
    p.add_argument("--camera-hz", type=float, default=10.0)
    p.add_argument("--no-camera", action="store_true")
    args, ros_args = p.parse_known_args()

    rclpy.init(args=ros_args)
    log = rclpy.logging.get_logger("gen3_viewer").info
    standin = None
    if args.source == "fake":
        arm = FakeArm()
    else:
        if args.source == "standin":
            from gen3.testing import standin as make_standin
            standin = make_standin()
            standin.__enter__()
        arm = RealArm(args.ip, log)
    camera = None if args.no_camera else Camera(f"rtsp://{args.ip}/color",
                                                fake=args.source != "arm")
    node = Viewer(arm, camera, args.hz, args.camera_hz)
    node.get_logger().info(f"publishing the Gen3 ({args.source}"
                           + (f" at {args.ip}" if args.source == "arm" else "") + ")")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.alive = False
        if hasattr(arm, "close"):
            arm.close()
        if standin is not None:
            standin.__exit__(None, None, None)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
