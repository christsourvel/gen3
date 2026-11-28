"""A Kinova Gen3 with a Robotiq gripper (the lab's: 7-DOF, 2F-140), behind one interface (gen3.arm.Arm).

    from gen3 import make_arm
    with make_arm("kortex", ip="192.168.1.10", speed=0.05) as arm:
        arm.home()

Backends:
    kortex   Kinova's Kortex Python API (gen3.kortex.KortexArm)
    sim      a MuJoCo simulation of the same arm, gripper and camera (gen3.sim.SimArm)
    ros      ros2_kortex + MoveIt 2: planned, not written yet
"""

from gen3.arm import Arm, Cancelled, wait  # noqa: F401


def make_arm(backend: str = "kortex", **options) -> Arm:
    if backend == "kortex":
        from gen3.kortex import KortexArm
        return KortexArm(**options)
    if backend == "sim":
        from gen3.sim import SimArm
        return SimArm(**options)
    if backend == "ros":
        raise NotImplementedError("the ros2_kortex backend is not written yet")
    raise ValueError(f"unknown backend {backend!r} (kortex, sim, ros)")
