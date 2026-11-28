"""The robot side of gen3's ros backend (gen3.ros.RosArm). MIGRATION TODO: see ros/README.md.

    ros2 launch /opt/gen3/ros/arm.launch.py robot_ip:=192.168.1.10
    ros2 launch /opt/gen3/ros/arm.launch.py use_fake_hardware:=true     # no arm

Starts ros2_kortex's hardware interface (or fake hardware) under ros2_control, the
controllers RosArm uses, robot_state_publisher and MoveIt's move_group (inverse
kinematics and Cartesian paths). The 7-DOF Gen3 with the lab's Robotiq 2F-140 by default.

Not Kinova's kortex_bringup, for four reasons:
- Kinova's controllers file names the 2F-85's gripper joint whatever gripper:= says; with
  the 2F-140 its gripper controller cannot start. Here it is the gripper's own.
- On ROS 2 Lyrical the controller manager no longer passes its parameters file to the
  controllers, so each spawner is given it (--param-file; harmless on Jazzy);
  kortex_bringup's are not, and on Lyrical its controllers fail to configure.
- Kinova's MoveIt configuration is for the 2F-85 only; for the 2F-140 its semantic
  description (SRDF) is stripped of the 2F-85's gripper group, so the arm group alone is
  used (the robot description, from kortex_description, has the 2F-140).
- The arm's force estimate: force_torque_sensor_broadcaster publishes the wrench the
  patched driver exports (docker/ros2_kortex/patch_driver.py), on
  /force_torque_sensor_broadcaster/wrench. Real arm only, as is fault_controller.
"""

import os
import re
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

MOVEIT_PACKAGE = "kinova_gen3_7dof_robotiq_2f_85_moveit_config"
ARM_JOINTS = [f"joint_{k}" for k in range(1, 8)]
GRIPPER_JOINTS = {"robotiq_2f_140": "finger_joint", "robotiq_2f_85": "robotiq_85_left_knuckle_joint"}


def srdf_for(text: str, gripper: str) -> str:
    """Kinova's SRDF (written for the 2F-85), without the 2F-85's gripper if another is on."""
    if gripper == "robotiq_2f_85":
        return text
    text = re.sub(r'<group name="gripper">.*?</group>\s*', "", text, flags=re.S)
    text = re.sub(r'<group_state name="[^"]*" group="gripper">.*?</group_state>\s*', "", text,
                  flags=re.S)
    text = re.sub(r"<end_effector [^>]*/>\s*", "", text)
    text = re.sub(r"<passive_joint [^>]*/>\s*", "", text)
    return re.sub(r'<disable_collisions [^>]*robotiq_85[^>]*/>\s*', "", text)


def controllers_file(gripper_joint: str) -> str:
    """kortex_description's controllers for the 7-DOF Gen3, with the gripper's joint and
    the force broadcaster added; written to a temporary file for the spawners."""
    path = os.path.join(get_package_share_directory("kortex_description"),
                        "arms", "gen3", "7dof", "config", "ros2_controllers.yaml")
    with open(path) as f:
        config = yaml.safe_load(f)
    config["robotiq_gripper_controller"]["ros__parameters"]["joint"] = gripper_joint
    # Lyrical's controller manager limits every command to the joint limits by default,
    # and takes a continuous joint's +pi and -pi as a whole turn apart: a trajectory that
    # crosses the wrap (Kinova's Home has joint_3 at 180 deg) becomes a full-speed sweep
    # the long way round. Jazzy's did not limit; the arm keeps its own limits.
    config["controller_manager"]["ros__parameters"]["enforce_command_limits"] = False
    config["controller_manager"]["ros__parameters"]["force_torque_sensor_broadcaster"] = {
        "type": "force_torque_sensor_broadcaster/ForceTorqueSensorBroadcaster"}
    config["force_torque_sensor_broadcaster"] = {"ros__parameters": {
        "frame_id": "end_effector_link",
        "interface_names": {
            "force": {axis: f"tcp_fts/force.{axis}" for axis in "xyz"},
            "torque": {axis: f"tcp_fts/torque.{axis}" for axis in "xyz"}}}}
    handle = tempfile.NamedTemporaryFile("w", prefix="gen3_controllers_", suffix=".yaml",
                                         delete=False)
    with handle:
        yaml.safe_dump(config, handle)
    return handle.name


def launch_setup(context, *args, **kwargs):
    value = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    fake = value("use_fake_hardware").lower() == "true"
    gripper = value("gripper")
    gripper_joint = value("gripper_joint_name") or GRIPPER_JOINTS.get(gripper, "finger_joint")
    mappings = {
        "robot_ip": value("robot_ip"),
        "use_fake_hardware": "true" if fake else "false",
        "gripper": gripper,
        "gripper_joint_name": gripper_joint,
        "dof": "7",
        "gripper_max_velocity": value("gripper_max_velocity"),
        "gripper_max_force": value("gripper_max_force"),
        "use_internal_bus_gripper_comm": "true",
    }
    description = os.path.join(get_package_share_directory("kortex_description"),
                               "robots", "gen3.xacro")
    moveit = (MoveItConfigsBuilder("gen3", package_name=MOVEIT_PACKAGE)
              .robot_description(file_path=description, mappings=mappings)
              .trajectory_execution(file_path="config/moveit_controllers.yaml")
              .planning_pipelines(pipelines=["ompl"])
              .to_moveit_configs())
    with open(os.path.join(get_package_share_directory(MOVEIT_PACKAGE), "config", "gen3.srdf")) as f:
        moveit.robot_description_semantic = {"robot_description_semantic": srdf_for(f.read(), gripper)}
    # MoveIt may run arm trajectories itself (for planning added later); RosArm sends its
    # own to the controller. The 2F-85's gripper controller entry is dropped.
    moveit.trajectory_execution["moveit_simple_controller_manager"] = {
        "controller_names": ["joint_trajectory_controller"],
        "joint_trajectory_controller": {"type": "FollowJointTrajectory", "joints": ARM_JOINTS,
                                        "action_ns": "follow_joint_trajectory", "default": True}}

    controllers = controllers_file(gripper_joint)

    def spawner(name, *extra, condition=True):
        return [Node(package="controller_manager", executable="spawner", output="log",
                     arguments=[name, "--controller-manager", "/controller_manager",
                                "--param-file", controllers, *extra])] if condition else []

    return [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             output="log", parameters=[moveit.robot_description]),
        Node(package="controller_manager", executable="ros2_control_node", output="both",
             parameters=[controllers],
             remappings=[("~/robot_description", "/robot_description")]),
        *spawner("joint_state_broadcaster"),
        *spawner("joint_trajectory_controller"),
        *spawner("twist_controller", "--inactive"),
        *spawner("robotiq_gripper_controller", condition=bool(gripper)),
        *spawner("fault_controller", condition=not fake),
        *spawner("force_torque_sensor_broadcaster", condition=not fake),
        Node(package="moveit_ros_move_group", executable="move_group", output="log",
             parameters=[moveit.to_dict()]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_ip", default_value="192.168.1.10"),
        DeclareLaunchArgument("use_fake_hardware", default_value="false",
                              description="ros2_control's mock hardware instead of the arm"),
        DeclareLaunchArgument("gripper", default_value="robotiq_2f_140",
                              choices=["", "robotiq_2f_85", "robotiq_2f_140"]),
        DeclareLaunchArgument("gripper_joint_name", default_value="",
                              description="default: the gripper's (finger_joint for the 2F-140)"),
        DeclareLaunchArgument("gripper_max_velocity", default_value="100.0"),
        DeclareLaunchArgument("gripper_max_force", default_value="100.0"),
        OpaqueFunction(function=launch_setup),
    ])
