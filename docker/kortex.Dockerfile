# The Kortex backend's environment: gen3 + Kinova's Kortex Python API.
# kortex_api pins protobuf to 3.20 or older, which is why it lives here and not in
# the environment of whatever project uses the arm. A project extends this image
# with its own packages and mounts its code:
#
#   docker build -f docker/kortex.Dockerfile -t gen3-kortex .
#   docker run --rm -it --network host -v ~/learn-BTs-from-video:/work -w /work gen3-kortex
#
# --network host: the arm is on the lab network (default address 192.168.1.10).
# Python 3.15, the newest: protobuf 3.20 has no compiled extension past 3.10, so it runs
# as pure Python (it calls datetime.utcfromtimestamp, deprecated: a Python that removes it
# breaks the import). kortex_api 2.8.0 is tested here (tests/test_kortex_real_messages.py).
# The depth stream's pipeline is checked against a fake RTSP server:
# tests/gst/run.sh.
FROM python:3.15-slim
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# GStreamer for the vision module's depth stream (gen3.camera.DepthStream runs
# gst-launch-1.0: rtspsrc and rtpgstdepay are in the "good" plugins).
RUN apt-get update && apt-get install -y --no-install-recommends \
        gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir \
        https://artifactory.kinovaapps.com/artifactory/generic-public/kortex/API/2.8.0/kortex_api-2.8.0.post5-py3-none-any.whl \
        opencv-python-headless pytest

COPY . /opt/gen3
RUN python3 -m pip install --no-cache-dir -e /opt/gen3
