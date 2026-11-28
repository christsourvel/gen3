# Robot models for the simulated arm (gen3.sim)

Copied from the diploma thesis's `takeover_kinova/models`:

- `kinova_gen3/`: the Kinova Gen3 **7-DOF** arm with the vision module in its bracelet,
  the lab's arm (7 actuators, checked on the arm 2026-11-24). From
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) commit cda5236,
  unchanged; its `pinch_site` is the URDF's `end_effector_link`, the frame the Kortex
  API reports. Licence: `kinova_gen3/LICENSE` (BSD-3-Clause, Kinova inc.). gen3.sim uses it.
- `kinova_gen3_6dof/`: the Gen3 6-DOF, kept for reference only (it was taken for the
  lab's arm until 2026-11-24). Meshes from Kinova's
  [ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex)
  `kortex_description/arms/gen3/6dof` (commit of 2026-09-18, #429), unchanged;
  `gen3_6dof.xml` written for the thesis from that URDF. Licence:
  `kinova_gen3_6dof/LICENSE` (BSD-3-Clause, Kinova inc.).
- `robotiq_2f140/`: the Robotiq **2F-140**, the lab's gripper (14 cm between the pads open,
  2026-11-24). `2f140.xml` written from Robotiq's description in ros2_robotiq_gripper
  (`robotiq_description/urdf/robotiq_2f_140_macro.urdf.xacro`: joint origins, mimic ratios as
  equality constraints, inertias); meshes unchanged. Fingertips 23.8 mm lower closed than open
  (Robotiq's manual: 23.5); its box pads open to 128.5 mm, the real fingertips to 140. Names as
  Menagerie's 2F-85, so code for one runs the other. Licence: `robotiq_2f140/LICENSE`
  (BSD-3-Clause, PickNik Robotics). gen3.sim uses it.
- `robotiq_2f85/`: the Robotiq 2F-85, from MuJoCo Menagerie commit cda5236, unchanged, kept for
  reference. Licence: `robotiq_2f85/LICENSE` (BSD-2-Clause, ROS-Industrial).

gen3.sim mounts the gripper on `end_effector_link` unrotated, as kortex_description's
`robotiq_2f_85` macro does (origin 0 0 0): its fingers then close along the flange's x,
as on the lab's arm (2026-11-24).
