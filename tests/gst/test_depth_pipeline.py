"""gen3.camera.DepthStream through real GStreamer against fake_rtsp_depth.py: the
frames come out whole, the right size and the right values. Run by run.sh."""
import os

import numpy as np
import pytest

from gen3.camera import DepthStream

W, H = 480, 270
ADDRESS = os.environ.get("GEN3_FAKE_RTSP")
pytestmark = pytest.mark.skipif(not ADDRESS, reason="needs fake_rtsp_depth.py (tests/gst/run.sh)")


def expected():
    return ((np.arange(W * H, dtype=np.int64) * 7) % 65536).astype(np.uint16).reshape(H, W)


@pytest.mark.parametrize("tcp", [True, False])
def test_the_real_pipeline_gives_the_served_frame(tcp):
    with DepthStream(ADDRESS, W, H, tcp=tcp) as stream:
        frames = []
        t = 0.0
        for _ in range(5):
            frame = stream.wait_newer(t, timeout=15)
            assert frame is not None, stream.error
            frames.append(frame)
            t = stream.latest()[1]
    for frame in frames:
        assert frame.shape == (H, W) and (frame == expected()).all()


def test_a_stream_of_another_size_is_an_error_not_garbage():
    with DepthStream(ADDRESS, 424, 240) as stream:
        assert stream.wait_newer(0.0, timeout=8) is None
        import time
        deadline = time.monotonic() + 10
        while stream.error is None and time.monotonic() < deadline:
            time.sleep(0.1)
    assert stream.error and "is not 424x240 16-bit" in stream.error, stream.error


def test_no_stream_there_is_said_plainly():
    import time
    with DepthStream(ADDRESS.split(":")[0] + ":9", W, H) as stream:
        deadline = time.monotonic() + 10
        while stream.error is None and time.monotonic() < deadline:
            time.sleep(0.1)
    assert stream.error and stream.error.startswith("cannot reach the depth stream"), stream.error
