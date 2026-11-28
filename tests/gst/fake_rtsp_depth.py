"""A fake vision module depth stream: rtsp://127.0.0.1:8554/depth serving one known
16-bit frame over and over, payloaded as Kinova's is (rtpgstpay, GRAY16_LE), so
gen3.camera.DepthStream's real GStreamer pipeline can be checked with no arm.
Runs with a Python that has PyGObject and GstRtspServer (Debian: python3-gi,
gir1.2-gst-rtsp-server-1.0). See run.sh."""
import sys

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstRtspServer", "1.0")
from gi.repository import GLib, Gst, GstRtspServer  # noqa: E402

W, H, PATH = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
# The frame: value = (row * W + column) * 7 mod 65536, little-endian
with open(PATH, "wb") as f:
    f.write(b"".join(((i * 7) % 65536).to_bytes(2, "little") for i in range(W * H)))

Gst.init(None)
server = GstRtspServer.RTSPServer()
server.set_service("8554")
factory = GstRtspServer.RTSPMediaFactory()
factory.set_launch(f"( multifilesrc location={PATH} loop=true "
                   f"caps=video/x-raw,format=GRAY16_LE,width={W},height={H},framerate=15/1 "
                   "! rtpgstpay name=pay0 pt=96 )")
factory.set_shared(True)
server.get_mount_points().add_factory("/depth", factory)
server.attach(None)
print("serving rtsp://127.0.0.1:8554/depth", flush=True)
GLib.MainLoop().run()
