# The Gen3 viewer for Foxglove: joint states, the arm model and the vision module's
# colour stream, served by foxglove_bridge on port 8765 (viewer/). Read-only: it can
# run next to whatever drives the arm.
#
# Builds on gen3-ros2-kortex (docker/ros2_kortex.Dockerfile: ROS 2 Lyrical and
# kortex_description) and adds foxglove_bridge, OpenCV, and gen3 with Kinova's Kortex
# Python API in a venv: kortex_api pins protobuf 3.20, which stays out of ROS's Python.
#
#   docker build -f docker/ros2_kortex.Dockerfile -t gen3-ros2-kortex .
#   docker build -f docker/viewer.Dockerfile -t gen3-viewer .
#   docker compose -f docker/compose.yaml up viewer          # GEN3_SOURCE=fake to try it
FROM gen3-ros2-kortex

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-foxglove-bridge python3-opencv python3-venv \
    && rm -rf /var/lib/apt/lists/*

# --system-site-packages: rclpy and OpenCV from the system, kortex_api's protobuf 3.20
# from the venv (pure Python on this interpreter)
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
RUN python3 -m venv --system-site-packages /opt/gen3-venv \
    && /opt/gen3-venv/bin/pip install --no-cache-dir \
        https://artifactory.kinovaapps.com/artifactory/generic-public/kortex/API/2.8.0/kortex_api-2.8.0.post5-py3-none-any.whl

COPY . /opt/gen3
RUN /opt/gen3-venv/bin/pip install --no-cache-dir --no-deps -e /opt/gen3

EXPOSE 8765
CMD ["ros2", "launch", "/opt/gen3/viewer/viewer.launch.py"]
