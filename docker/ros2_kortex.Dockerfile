# ros2_kortex (Kinova's ROS 2 driver) + MoveIt 2 for the lab's Gen3 7-DOF: the ROS environment
# (the Foxglove viewer builds on it). The lab's gripper is a Robotiq 2F-140: the driver and the
# description take gripper:=robotiq_2f_140, but Kinova ships MoveIt configurations for the
# 2F-85 only, so the one built here has a 2F-85.
#
# ROS 2 Jazzy (Ubuntu 24.04, Python 3.12) with ros2_kortex's jazzy branch: the distribution
# Kinova releases and supports ros2_kortex for. The driver itself is not on apt for Jazzy
# (on any processor), so it is built here either way. ROS 2 Lyrical, the newest LTS, builds
# too, with ros2_kortex's main branch (Kinova has none for Lyrical; main follows Rolling):
#   --build-arg ROS_DISTRO=lyrical --build-arg ROS2_KORTEX_REF=main
# but Kinova's kortex_bringup cannot configure its controllers there.
# Builds on x86-64 and arm64 (Apple Silicon, Jetson): patch_arch.py swaps in
# Kinova's arm64 build of the C++ Kortex library, which upstream does not fetch.
#
#   docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .
#   docker run --rm -it --network host gen3-ros2-kortex \
#     ros2 launch kortex_bringup gen3.launch.py robot_ip:=192.168.1.10 dof:=7 gripper:=robotiq_2f_140 \
#       gripper_joint_name:=finger_joint
ARG ROS_DISTRO=jazzy
FROM ros:${ROS_DISTRO}-ros-base
ARG ROS_DISTRO

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3-colcon-common-extensions python3-vcstool \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
ARG ROS2_KORTEX_REF=jazzy
RUN git clone --depth 1 -b ${ROS2_KORTEX_REF} https://github.com/Kinovarobotics/ros2_kortex.git src/ros2_kortex \
    && git -C src/ros2_kortex log -1 --format='ros2_kortex %H %cs'
# Not released for this distribution (ros2_kortex-not-released.*.repos), minus the
# Gazebo simulation plugin. ros2_control and its controllers come from apt.
RUN cd src \
    && git clone --depth 1 -b main https://github.com/picknikrobotics/picknik_controllers.git \
    && git clone --depth 1 -b main https://github.com/picknikrobotics/ros2_robotiq_gripper.git \
    && git clone --depth 1 -b ros2 https://github.com/tylerjw/serial.git

RUN apt-get update && rosdep update --rosdistro ${ROS_DISTRO} \
    && rosdep install --ignore-src --from-paths src -y -r --rosdistro ${ROS_DISTRO} \
    && rm -rf /var/lib/apt/lists/*

COPY docker/ros2_kortex/patch_arch.py /tmp/patch_arch.py
RUN python3 /tmp/patch_arch.py src/ros2_kortex

# CMAKE_POLICY_VERSION_MINIMUM: CMake 4 (Lyrical's) refuses projects that ask for a CMake
# older than 3.5 (serial does), unless told which policies to assume; Jazzy's 3.28 ignores it.
RUN source /opt/ros/${ROS_DISTRO}/setup.bash \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
         --parallel-workers 3 \
         --packages-up-to kortex_driver kortex_bringup kinova_gen3_7dof_robotiq_2f_85_moveit_config \
    && test -d install/kinova_gen3_7dof_robotiq_2f_85_moveit_config

# The library check: link Kinova's prebuilt library with this image's compiler
# and run it (see smoke_test.cpp).
COPY docker/ros2_kortex/smoke_test.cpp /tmp/smoke_test.cpp
RUN LIB=$(find /ws/build/kortex_driver -name libKortexApiCpp.a | head -1) \
    && echo "linking $LIB" \
    && g++ -std=c++14 -D_OS_UNIX=1 -I/ws/install/kortex_api/include/kortex_api \
         /tmp/smoke_test.cpp "$LIB" -lpthread -o /usr/local/bin/kortex_smoke_test

ENV ROS_DISTRO=${ROS_DISTRO}
RUN echo "source /opt/ros/${ROS_DISTRO}/setup.bash && source /ws/install/setup.bash" >> /root/.bashrc
ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/${ROS_DISTRO}/setup.bash && source /ws/install/setup.bash && exec \"$@\"", "--"]
CMD ["bash"]
