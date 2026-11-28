# The environment of gen3's ros backend (gen3.ros.RosArm). MIGRATION TODO: ros/README.md.
# Builds on gen3-ros2-kortex (ROS 2 Lyrical, ros2_kortex, MoveIt 2) and adds the patched
# driver (docker/ros2_kortex/patch_driver.py: the arm's force estimate, twists in
# single-level servoing), GStreamer and OpenCV for the camera streams, and gen3.
#
#   docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .     # once
#   docker build -f docker/ros.Dockerfile -t gen3-ros .
#   docker run --rm -it --network host gen3-ros \
#     ros2 launch /opt/gen3/ros/arm.launch.py robot_ip:=192.168.1.10
#   docker run --rm -v "$PWD":/opt/gen3 gen3-ros bash /opt/gen3/tests/ros/run.sh   # fake hardware
FROM gen3-ros2-kortex

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pytest python3-opencv \
        gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
    && rm -rf /var/lib/apt/lists/*

COPY docker/ros2_kortex/patch_driver.py /tmp/patch_driver.py
RUN python3 /tmp/patch_driver.py src/ros2_kortex \
    && source /opt/ros/${ROS_DISTRO}/setup.bash \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
         --packages-select kortex_driver

# gen3 on the path rather than installed: it needs only numpy (ROS's), and pip into
# the system Python is refused (PEP 668).
COPY . /opt/gen3
ENV PYTHONPATH=/opt/gen3
