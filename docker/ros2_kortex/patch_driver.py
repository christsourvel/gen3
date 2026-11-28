"""Two changes to ros2_kortex's hardware interface (kortex_driver) for gen3's ros backend.
MIGRATION TODO: both are unchecked on the arm.

1. The force on the tool. The driver reads the arm's cyclic feedback, which carries
   the arm's own estimate of the external wrench on the tool (BaseFeedback's
   tool_external_wrench_force_* / _torque_*: what the Kortex API backend's
   tool_force() and move_until_contact() read), but exports no state interface for
   it. This exports it as tcp_fts/force.{x,y,z} and tcp_fts/torque.{x,y,z}, for
   force_torque_sensor_broadcaster (ros/arm.launch.py) to publish.

2. Single-level servoing is not a fault. read() adds
   `active_state == ARMSTATE_SERVOING_READY` to its fault count, which flags the arm
   leaving low-level servoing. But the twist controller puts the arm in single-level
   servoing on purpose, where that is its normal state, and write() sends nothing
   (no twist, no gripper command) while the count is non-zero. This counts it only
   in low-level servoing.

    python3 patch_driver.py <path to ros2_kortex>

Fails loudly if the source no longer looks as expected (upstream changed). Written
against ros2_kortex jazzy 462dab9 (2026-09-08) and main b2aa46b (2026-09-18).
"""

import sys
from pathlib import Path

MARK = "gen3/docker/ros2_kortex/patch_driver.py"


def replace_once(text: str, old: str, new: str, where: Path) -> str:
    if text.count(old) != 1:
        sys.exit(f"{where}: expected exactly one of {old.strip()[:70]!r}; upstream changed")
    return text.replace(old, new)


def patch(root: Path) -> None:
    hpp = root / "kortex_driver" / "include" / "kortex_driver" / "hardware_interface.hpp"
    cpp = root / "kortex_driver" / "src" / "hardware_interface.cpp"
    text = hpp.read_text()
    if MARK in text:
        print(f"{hpp}: already patched")
        return
    text = replace_once(text, "  double in_fault_;\n",
                        "  double in_fault_;\n"
                        f"  // Patched ({MARK}): the arm's estimate of the wrench on the tool.\n"
                        "  double tool_wrench_[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};\n", hpp)
    hpp.write_text(text)

    text = cpp.read_text()
    exports = "".join(
        f'  state_interfaces.emplace_back(hardware_interface::StateInterface(\n'
        f'    "tcp_fts", "{name}", &tool_wrench_[{k}]));\n'
        for k, name in enumerate(["force.x", "force.y", "force.z",
                                  "torque.x", "torque.y", "torque.z"]))
    text = replace_once(text, "  return state_interfaces;\n",
                        f"  // Patched ({MARK}): the wrench on the tool, for\n"
                        "  // force_torque_sensor_broadcaster.\n"
                        + exports + "\n  return state_interfaces;\n", cpp)
    reads = "".join(
        f"  tool_wrench_[{k}] = feedback_.base().tool_external_wrench_{field}();\n"
        for k, field in enumerate(["force_x", "force_y", "force_z",
                                   "torque_x", "torque_y", "torque_z"]))
    anchor = ("  in_fault_ = (feedback_.base().active_state() == "
              "Kinova::Api::Common::ArmState::ARMSTATE_IN_FAULT);\n")
    text = replace_once(text, anchor,
                        anchor + f"\n  // Patched ({MARK}): the arm's estimate of the wrench on the tool.\n"
                        + reads, cpp)
    text = replace_once(
        text,
        "  in_fault_ += (feedback_.base().active_state() == k_api::Common::ARMSTATE_SERVOING_READY);\n",
        f"  // Patched ({MARK}): SERVOING_READY is the normal state in single-level\n"
        "  // servoing (the twist controller's); only in low-level servoing does it mean the\n"
        "  // arm dropped out.\n"
        "  in_fault_ += (arm_mode_ == k_api::Base::ServoingMode::LOW_LEVEL_SERVOING &&\n"
        "                feedback_.base().active_state() == k_api::Common::ARMSTATE_SERVOING_READY);\n",
        cpp)
    cpp.write_text(text)
    print(f"{cpp}: patched (wrench state interfaces; single-level servoing not a fault)")


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
