# Robot models for the simulated arm (gen3.sim)

Copied from the diploma thesis's `takeover_kinova/models`:

- `kinova_gen3/`: the Kinova Gen3 **7-DOF** arm with the vision module in its bracelet,
  the lab's arm (7 actuators, checked on the arm 2026-11-24). From
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) commit cda5236,
  unchanged; its `pinch_site` is the URDF's `end_effector_link`, the frame the Kortex
  API reports. Licence: `kinova_gen3/LICENSE` (BSD-3-Clause, Kinova inc.). gen3.sim uses it.
- `robotiq_2f140/`: the Robotiq **2F-140**, the lab's gripper (14 cm between the pads open,
  2026-11-24). `2f140.xml` written from Robotiq's description in ros2_robotiq_gripper
  (`robotiq_description/urdf/robotiq_2f_140_macro.urdf.xacro`: joint origins, mimic ratios as
  equality constraints, inertias); meshes unchanged. Fingertips 23.8 mm lower closed than open
  (Robotiq's manual: 23.5); its box pads open to 128.5 mm, the real fingertips to 140. Licence: `robotiq_2f140/LICENSE`
  (BSD-3-Clause, PickNik Robotics). gen3.sim uses it.

gen3.sim mounts the gripper on `end_effector_link` unrotated (origin 0 0 0): its fingers
then close along the flange's x, as on the lab's arm (2026-11-24).
