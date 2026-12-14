# gen3 on ROS 2: the ros backend (gen3.ros.RosArm, MIGRATION TODO: ros/README.md) and the
# Foxglove viewer (viewer/). Builds on gen3-ros2-kortex (ROS 2 Jazzy, ros2_kortex, MoveIt 2)
# and adds:
#   - the patched driver (docker/ros2_kortex/patch_driver.py: the arm's force estimate,
#     twists in single-level servoing), GStreamer and OpenCV, for the ros backend;
#   - foxglove_bridge, and Kinova's Kortex Python API in a venv for the viewer's read-only
#     session: kortex_api pins protobuf 3.20, which stays out of ROS's Python.
#
#   docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .     # once
#   docker build -f docker/ros.Dockerfile -t gen3-ros .
#   docker run --rm -it --network host gen3-ros \
#     ros2 launch /opt/gen3/ros/arm.launch.py robot_ip:=192.168.1.10
#   docker run --rm -v "$PWD":/opt/gen3 gen3-ros bash /opt/gen3/tests/ros/run.sh   # fake hardware
#   docker compose -f docker/compose.yaml up viewer          # GEN3_SOURCE=fake to try it
FROM gen3-ros2-kortex

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pytest python3-opencv python3-venv ros-${ROS_DISTRO}-foxglove-bridge \
        gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
    && rm -rf /var/lib/apt/lists/*

COPY docker/ros2_kortex/patch_driver.py /tmp/patch_driver.py
RUN python3 /tmp/patch_driver.py src/ros2_kortex \
    && source /opt/ros/${ROS_DISTRO}/setup.bash \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
         --packages-select kortex_driver

# The viewer's venv: --system-site-packages for rclpy, numpy and OpenCV from the system,
# kortex_api's protobuf 3.20 from the venv (pure Python on this interpreter; the launch
# file sets PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python for the viewer only).
RUN python3 -m venv --system-site-packages /opt/gen3-venv \
    && /opt/gen3-venv/bin/pip install --no-cache-dir \
        https://artifactory.kinovaapps.com/artifactory/generic-public/kortex/API/2.8.0/kortex_api-2.8.0.post5-py3-none-any.whl

# gen3 on the path rather than installed, for both Pythons: it needs only numpy (ROS's),
# pip into the system Python is refused (PEP 668), and a mounted checkout replaces it.
COPY . /opt/gen3
ENV PYTHONPATH=/opt/gen3

EXPOSE 8765
