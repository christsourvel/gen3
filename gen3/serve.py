"""The arm over a socket: for a program whose Python cannot load the Kortex API
(kortex_api 2.8 pins protobuf 3.20, which clashes with a newer protobuf in the same process).

    python -m gen3.serve --ip 192.168.1.10                   # the arm, on port 9900
    python -m gen3.serve --sim --scene boxes.yaml            # the simulated arm, with boxes on its table

and in the other program:

    from gen3.remote import RemoteArm
    with RemoteArm('localhost', 9900) as arm:                # the same calls as any Arm
        arm.move_to([0.45, 0.0, 0.10], 0.0)

One JSON object per line each way: {"method", "args", "kwargs"} in, {"result",
"last_error"} or {"error"} out. Only the methods in METHODS can be called. Each
connection is served in its own thread, so stop() on a second connection stops
a motion running on the first. The server holds the one Kortex session.

``--base x,y,z`` puts the arm's base where the caller's frame has it (a
table's), as make_arm's ``base`` does; ``--scene`` (simulation only) is a
YAML list of boxes: {name, size: [x, y, z], pos: [x, y] or [x, y, z], yaw}.
"""

import argparse
import json
import os
import socketserver
import sys
import threading
from typing import Optional

import numpy as np

METHODS = {
    'reach', 'move_to', 'grip_pose', 'follow', 'move_until_contact', 'send_twist',
    'move_joints', 'home', 'rest', 'stop', 'joints_for', 'reachable',
    'set_gripper', 'gripper_position', 'holding',
    'status', 'ready', 'clear_faults', 'tool_pose', 'joint_positions', 'tool_point',
    'tool_force', 'camera_intrinsics', 'camera_pose',
    # the simulation's own, for tests
    'object_pose', 'objects', 'now', 'sleep',
}
MOTIONS = {'reach', 'move_to', 'follow', 'move_until_contact', 'send_twist', 'move_joints',
           'home', 'rest', 'set_gripper'}
PORT = 9900


def plain(value):
    """JSON-ready: arrays as lists, numbers as numbers."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def handler_for(arm, lock: threading.Lock):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.moved = False
            try:
                self._serve()
            except (OSError, ValueError):        # the connection broke under us
                pass
            finally:
                # The caller is gone (it ended, crashed, or lost the network):
                # a motion it started does not go on without it.
                if self.moved:
                    try:
                        arm.stop()
                    except Exception:            # noqa: BLE001 - nothing more to do
                        pass

        def _while_watched(self, motion, args, kwargs):
            """Run a motion while watching the connection: if the caller goes
            away meanwhile (nothing else arrives on it during a motion), the
            arm is stopped at once, not when the motion would have ended."""
            done = threading.Event()

            def watch():
                import select
                import socket as _socket
                while not done.is_set():
                    ready, _, _ = select.select([self.connection], [], [], 0.05)
                    if not ready:
                        continue
                    try:
                        gone = self.connection.recv(1, _socket.MSG_PEEK) == b''
                    except OSError:
                        gone = True
                    if gone:
                        try:
                            arm.stop()
                        except Exception:        # noqa: BLE001 - nothing more to do
                            pass
                    return
            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            try:
                return motion(*args, **kwargs)
            finally:
                done.set()
                watcher.join(timeout=1.0)

        def _serve(self) -> None:
            for line in self.rfile:
                try:
                    call = json.loads(line)
                    name = call.get('method')
                    if name not in METHODS or not hasattr(arm, name):
                        raise ValueError('no such method: %s' % name)
                    args, kwargs = call.get('args', []), call.get('kwargs', {})
                    if name == 'stop':           # never waits behind a motion
                        result = arm.stop()
                    else:
                        self.moved = self.moved or name in MOTIONS
                        with lock:
                            if name in MOTIONS:
                                result = self._while_watched(getattr(arm, name), args, kwargs)
                            else:
                                result = getattr(arm, name)(*args, **kwargs)
                    reply = {'result': plain(result), 'last_error': arm.last_error}
                except Exception as e:           # noqa: BLE001 - goes back to the caller
                    reply = {'error': '%s: %s' % (type(e).__name__, e)}
                try:
                    self.wfile.write((json.dumps(reply) + '\n').encode())
                    self.wfile.flush()
                except OSError:                  # the caller has gone
                    break
    return Handler


class ArmServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, arm, host: str = '0.0.0.0', port: int = PORT):
        super().__init__((host, port), handler_for(arm, threading.Lock()))
        self.arm = arm

    def start(self) -> 'ArmServer':
        """Serve in a thread (for tests); serve_forever() blocks instead."""
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


def add_scene(arm, path: str) -> None:
    import yaml
    with open(path) as f:
        boxes = yaml.safe_load(f) or []
    for b in boxes:
        arm.add_box(b['name'], size=b['size'], pos=b['pos'], yaw=float(b.get('yaw', 0.0)),
                    **{k: b[k] for k in ('rgba', 'mass') if k in b})


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ip', default='192.168.1.10')
    p.add_argument('--sim', action='store_true', help='the simulated arm (gen3.sim)')
    p.add_argument('--ros', action='store_true',
                   help='the arm through ROS 2 (gen3.ros; ros/arm.launch.py running): MIGRATION TODO')
    p.add_argument('--scene', help='simulation: boxes to put on the table (YAML)')
    p.add_argument('--view', action='store_true',
                   help="simulation: MuJoCo's window on it (on macOS run with mjpython)")
    p.add_argument('--base', default='0,0,0', help="the base in the caller's frame, x,y,z (m)")
    p.add_argument('--speed', type=float, default=0.05, help='m/s, every Cartesian move')
    p.add_argument('--joint-speed', type=float, default=15.0,
                   help='deg/s, every joint move (a limit you choose; start slow)')
    p.add_argument('--tcp-offset', type=float, default=None,
                   help="m from the flange (the face the gripper's coupling bolts onto) to the "
                        'grip point, the fingertips closed all the way. Default: '
                        "gen3.poses.TCP_OFFSET, 0.244, Robotiq's tool point for the 2F-140 with "
                        "its coupling; measure the lab's coupling and add 0.2333 (the manual)")
    p.add_argument('--turn-speed', type=float, default=30.0,
                   help='deg/s, the turn in every Cartesian move')
    p.add_argument('--host', default='127.0.0.1',
                   help='where to listen: this machine only by default (no one on the '
                        'network can move the arm); 0.0.0.0 inside a container, published '
                        'with -p 127.0.0.1:9900:9900')
    p.add_argument('--port', type=int, default=PORT)
    p.add_argument('--time-scale', type=float, default=1.0,
                   help='simulation: how fast time passes against the wall clock')
    args = p.parse_args(argv)
    base = [float(v) for v in args.base.split(',')]

    from gen3 import make_arm
    if args.sim:
        arm = make_arm('sim', base=base, speed=args.speed, joint_speed_deg=args.joint_speed,
                       time_scale=args.time_scale)
        if args.scene:
            add_scene(arm, args.scene)
        if args.view:
            arm.view()
    elif args.ros:
        extra = {} if args.tcp_offset is None else {'tcp_offset': args.tcp_offset}
        arm = make_arm('ros', ip=args.ip, base=base, speed=args.speed,
                       joint_speed_deg=args.joint_speed, turn_speed_deg=args.turn_speed, **extra)
    else:
        extra = {} if args.tcp_offset is None else {'tcp_offset': args.tcp_offset}
        arm = make_arm('kortex', ip=args.ip, base=base, speed=args.speed,
                       joint_speed_deg=args.joint_speed, turn_speed_deg=args.turn_speed, **extra,
                       username=os.environ.get('GEN3_USERNAME', 'admin'),
                       password=os.environ.get('GEN3_PASSWORD', 'admin'))
    arm.connect()
    server = ArmServer(arm, args.host, args.port)
    print('serving the %s arm on %s:%d (%.2f m/s, %.0f deg/s turns, %.0f deg/s joints, '
          'grip point %.4f m past the flange)' % (
              'simulated' if args.sim else 'ROS' if args.ros else 'Kortex', args.host, args.port, args.speed,
              args.turn_speed, args.joint_speed, getattr(arm, 'tcp_offset', float('nan'))),
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        try:
            arm.stop()
        finally:
            arm.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
