#!/bin/sh
# Check the depth stream's real GStreamer pipeline against a fake RTSP server, in
# the gen3-kortex image (which has GStreamer; the server's Python bindings are
# added here only):
#   docker build -f docker/kortex.Dockerfile -t gen3-kortex .
#   docker run --rm -v "$PWD":/opt/gen3 gen3-kortex sh /opt/gen3/tests/gst/run.sh
set -e
apt-get update -qq >/dev/null
apt-get install -y -qq --no-install-recommends python3-gi gir1.2-gst-rtsp-server-1.0 \
    gstreamer1.0-rtsp >/dev/null
/usr/bin/python3 /opt/gen3/tests/gst/fake_rtsp_depth.py 480 270 /tmp/depth.raw &
sleep 2
cd /opt/gen3 && GEN3_FAKE_RTSP=127.0.0.1:8554 python3 -m pytest -q -p no:cacheprovider tests/gst
