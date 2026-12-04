"""The tests never read this arm's own calibration file (calibration/gen3.json):
what it holds (the camera's shift, the table) would change what they expect."""
import pytest


@pytest.fixture(autouse=True)
def no_lab_calibration(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN3_CALIBRATION", str(tmp_path / "none.json"))
