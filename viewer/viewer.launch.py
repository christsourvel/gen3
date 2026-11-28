"""The Gen3 viewer: the arm model, its joint states and camera, served to Foxglove.

    ros2 launch /opt/gen3/viewer/viewer.launch.py source:=arm ip:=192.168.1.10
    ros2 launch /opt/gen3/viewer/viewer.launch.py source:=fake

Then in Foxglove: Open connection -> Foxglove WebSocket -> ws://localhost:8765, and
import viewer/foxglove_layout.json (Layouts -> Import) for the 3D view and camera.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    source = LaunchConfiguration("source")
    ip = LaunchConfiguration("ip")
    dof = LaunchConfiguration("dof")
    port = LaunchConfiguration("port")

    # the same model ros2_kortex's bringup builds, without its hardware plugin settings
    description = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]), " ",
        PathJoinSubstitution([FindPackageShare("kortex_description"), "robots", "kinova.urdf.xacro"]),
        " name:=kinova arm:=gen3 dof:=", dof, " prefix:=\"\" robot_ip:=", ip,
        " use_fake_hardware:=true fake_sensor_commands:=false gripper:=robotiq_2f_140",
        " use_internal_bus_gripper_comm:=false gripper_max_velocity:=100.0",
        " gripper_max_force:=100.0 gripper_joint_name:=finger_joint vision:=true",
    ])

    return LaunchDescription([
        DeclareLaunchArgument("source", default_value="arm", description="arm, fake or standin"),
        DeclareLaunchArgument("ip", default_value="192.168.1.10"),
        DeclareLaunchArgument("dof", default_value="7"),
        DeclareLaunchArgument("port", default_value="8765", description="Foxglove WebSocket port"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": ParameterValue(description, value_type=str)}]),
        ExecuteProcess(
            cmd=["/opt/gen3-venv/bin/python", "/opt/gen3/viewer/gen3_viewer.py",
                 "--source", source, "--ip", ip],
            output="screen"),
        Node(package="foxglove_bridge", executable="foxglove_bridge",
             parameters=[{"port": ParameterValue(port, value_type=int), "address": "0.0.0.0",
                          "send_buffer_limit": 50000000}]),
    ])
