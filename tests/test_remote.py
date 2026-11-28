"""The arm over a socket (gen3.serve, gen3.remote): the same calls give the same
answers as on the arm object itself; only listed methods can be called; stop()
gets through while a motion runs."""
import threading
import time

import numpy as np
import pytest

from gen3 import make_arm
from gen3.remote import RemoteArm, RemoteError
from gen3.serve import ArmServer


def serve(arm):
    server = ArmServer(arm, '127.0.0.1', 0).start()
    return server, server.server_address[1]


def test_through_kortex_a_move_and_the_gripper_go_through():
    from gen3.testing import standin
    with standin() as fake:
        fake.object_at = 0.5
        arm = make_arm('kortex', speed=0.05, move_timeout_s=1.0).connect()
        server, port = serve(arm)
        try:
            with RemoteArm('127.0.0.1', port) as remote:
                assert remote.move_to([0.45, 0.0, 0.10], 0.0) is True
                assert remote.tool_point() == pytest.approx([0.45, 0.0, 0.10])
                assert remote.set_gripper(1.0) and remote.holding()
                assert isinstance(remote.tool_force(), np.ndarray)
                assert remote.status()['firmware'] == '2.8.0'
                fake.abort_next = True
                assert remote.move_to([0.4, 0.0, 0.1], 0.0) is False
                assert 'CONTROL_JOINT_POSITION_LIMIT' in remote.last_error
        finally:
            server.shutdown()
            arm.close()


def test_only_the_listed_methods_can_be_called():
    from gen3.testing import standin
    with standin():
        arm = make_arm('kortex').connect()
        server, port = serve(arm)
        try:
            with RemoteArm('127.0.0.1', port) as remote:
                with pytest.raises(RemoteError, match='no such method'):
                    remote._call('close')
                with pytest.raises(RemoteError, match='no such method'):
                    remote._call('__init__')
        finally:
            server.shutdown()
            arm.close()


def test_stop_gets_through_while_a_motion_runs():
    from gen3.testing import standin
    with standin() as fake:
        fake.move_s = 30.0                       # a motion far longer than the test
        arm = make_arm('kortex', move_timeout_s=60.0).connect()
        server, port = serve(arm)
        try:
            with RemoteArm('127.0.0.1', port) as remote:
                out = {}
                t = threading.Thread(target=lambda: out.setdefault(
                    'ok', remote.move_to([0.4, 0.0, 0.2], 0.0)))
                t.start()
                time.sleep(0.3)
                remote.stop()
                t.join(timeout=3.0)
                assert not t.is_alive() and out['ok'] is False and fake.stops >= 1
        finally:
            server.shutdown()
            arm.close()


pytest.importorskip('mujoco')


def test_the_simulated_arm_with_a_base_offset_and_a_box_works_the_same():
    arm = make_arm('sim', base=(0.0, 0.0, 0.75), time_scale=None, depth_noise=0.0)
    arm.add_box('cube', size=[0.03, 0.03, 0.03], pos=[0.45, 0.05])
    arm.connect()
    server, port = serve(arm)
    try:
        with RemoteArm('127.0.0.1', port) as remote:
            assert remote.move_to([0.45, 0.05, 0.95], 0.0)
            assert remote.tool_point() == pytest.approx([0.45, 0.05, 0.95], abs=2e-3)
            assert remote.move_to([0.45, 0.05, 0.765], 0.0) and remote.set_gripper(1.0)
            assert remote.holding()
            assert remote.object_pose('cube')[:2] == pytest.approx([0.45, 0.05], abs=5e-3)
    finally:
        server.shutdown()
        arm.close()


def test_the_arm_stops_when_the_caller_that_moved_it_goes_away():
    from gen3.testing import standin
    with standin() as fake:
        fake.move_s = 30.0
        arm = make_arm('kortex', move_timeout_s=60.0).connect()
        server, port = serve(arm)
        try:
            remote = RemoteArm('127.0.0.1', port).connect()

            def caller():                         # the call fails when its connection goes
                try:
                    remote.move_to([0.4, 0.0, 0.2], 0.0)
                except (OSError, ValueError, RemoteError):
                    pass
            threading.Thread(target=caller, daemon=True).start()
            time.sleep(0.3)
            before = fake.stops
            remote.close()                        # it crashed, or the network went
            deadline = time.time() + 2.0          # the motion would take 30 s
            while fake.stops == before and time.time() < deadline:
                time.sleep(0.05)
            assert fake.stops > before
            time.sleep(1.0)                       # the first connection winds down
            n = fake.stops
            reader = RemoteArm('127.0.0.1', port).connect()   # only reading: no stop on leaving
            reader.status()
            reader.close()
            time.sleep(0.5)
            assert fake.stops == n
        finally:
            server.shutdown()
            arm.close()


def test_the_server_listens_on_this_machine_only_by_default():
    import argparse
    import gen3.serve as s
    import inspect
    assert "default='127.0.0.1'" in inspect.getsource(s.main)
