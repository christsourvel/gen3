"""An arm served by gen3.serve, with the same calls as any Arm (gen3.arm).

    with RemoteArm('localhost', 9900) as arm:
        arm.move_to([0.45, 0.0, 0.10], 0.0)

Needs nothing but the standard library and numpy: no kortex_api, any Python.
A motion blocks until the arm is done, as on the arm itself; ``cancel`` events
are not carried over (call stop(), from another thread, instead).
"""

import json
import socket
import threading
from typing import Optional

import numpy as np

from gen3.arm import Arm
from gen3.serve import PORT


class RemoteError(RuntimeError):
    """The server could not do what was asked (no such method, bad arguments)."""


class RemoteArm(Arm):

    def __init__(self, host: str = 'localhost', port: int = PORT, timeout_s: float = 120.0):
        self.host, self.port, self.timeout_s = host, int(port), timeout_s
        self._sock = self._file = None
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None

    def connect(self) -> 'RemoteArm':
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        self._file = self._sock.makefile('rwb')
        return self

    def close(self) -> None:
        # Shut the socket first: a thread waiting on a reply would otherwise
        # keep close() waiting until its motion ends; the server sees the caller
        # go at once (and stops the arm).
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for thing in (self._file, self._sock):
            if thing is not None:
                try:
                    thing.close()
                except OSError:
                    pass
        self._sock = self._file = None

    def _call(self, method: str, *args, **kwargs):
        if self._file is None:
            raise RemoteError('not connected (connect() first)')
        kwargs.pop('cancel', None)
        message = json.dumps({'method': method, 'args': _plain(args), 'kwargs': _plain(kwargs)})
        with self._lock:
            self._file.write((message + '\n').encode())
            self._file.flush()
            line = self._file.readline()
        if not line:
            raise RemoteError('the server closed the connection')
        reply = json.loads(line)
        if 'error' in reply:
            raise RemoteError(reply['error'])
        self.last_error = reply.get('last_error')
        return reply['result']

    # ---- motion ------------------------------------------------------------------
    def reach(self, pose, cancel=None) -> bool:
        return self._call('reach', list(pose))

    def move_to(self, point, yaw: float, cancel=None) -> bool:
        return self._call('move_to', list(point), float(yaw))

    def grip_pose(self, point, yaw: float) -> list:
        return self._call('grip_pose', list(point), float(yaw))

    def follow(self, poses, blend: float = 0.0, cancel=None) -> bool:
        return self._call('follow', [list(p) for p in poses], blend)

    def move_until_contact(self, direction, force: float = 8.0, max_distance: float = 0.10,
                           speed: float = 0.02, cancel=None) -> bool:
        return self._call('move_until_contact', list(direction), force, max_distance, speed)

    def send_twist(self, linear, angular=(0.0, 0.0, 0.0), frame: str = 'base') -> bool:
        return self._call('send_twist', list(linear), list(angular), frame)

    def move_joints(self, degrees, cancel=None) -> bool:
        return self._call('move_joints', list(degrees))

    def home(self, cancel=None) -> bool:
        return self._call('home')

    def rest(self, cancel=None) -> bool:
        return self._call('rest')

    def stop(self) -> None:
        """On a connection of its own, so it is not queued behind a motion."""
        with socket.create_connection((self.host, self.port), timeout=5.0) as s:
            s.sendall(b'{"method": "stop"}\n')
            s.makefile('rb').readline()

    def joints_for(self, pose):
        return self._call('joints_for', list(pose))

    # ---- gripper -------------------------------------------------------------------
    def set_gripper(self, position: float, cancel=None) -> bool:
        return self._call('set_gripper', float(position))

    def gripper_position(self):
        return self._call('gripper_position')

    def holding(self) -> bool:
        return self._call('holding')

    # ---- state ---------------------------------------------------------------------
    def status(self) -> dict:
        return self._call('status')

    def clear_faults(self) -> None:
        self._call('clear_faults')

    def tool_pose(self) -> list:
        return self._call('tool_pose')

    def joint_positions(self) -> list:
        return self._call('joint_positions')

    def tool_point(self) -> np.ndarray:
        return np.asarray(self._call('tool_point'), dtype=float)

    def tool_force(self) -> np.ndarray:
        return np.asarray(self._call('tool_force'), dtype=float)

    def camera_intrinsics(self, sensor: str = 'color') -> dict:
        return self._call('camera_intrinsics', sensor)

    def camera_pose(self, sensor: str = 'color') -> np.ndarray:
        return np.asarray(self._call('camera_pose', sensor), dtype=float)

    # ---- the simulation's own (tests) ------------------------------------------------
    def object_pose(self, name: str) -> list:
        return self._call('object_pose', name)

    def now(self) -> float:
        return self._call('now')

    def sleep(self, seconds: float, cancel=None) -> None:
        self._call('sleep', float(seconds))


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
