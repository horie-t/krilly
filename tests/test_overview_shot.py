"""俯瞰の撮影 (#192): StillCamera と overview_shot のテスト (カメラはフェイク)。"""

from __future__ import annotations

import csv
import json

import numpy as np

from krilly.hal.still_camera import StillCamera, describe_metadata
from scripts.overview_shot import next_index, parse_command, save_shot


class FakePicam2:
    def __init__(self, model="imx708"):
        self.camera_properties = {"Model": model}
        self.controls = []
        self.lens = 1.7
        self.closed = False

    def set_controls(self, c):
        self.controls.append(dict(c))
        if "LensPosition" in c:
            self.lens = c["LensPosition"]

    def capture_array(self, name="main"):
        return np.zeros((2592, 4608, 3), np.uint8)

    def capture_metadata(self):
        return {"ExposureTime": 12000, "AnalogueGain": 2.5, "LensPosition": self.lens,
                "ColourGains": (1.9, 1.6)}

    def stop(self):
        pass

    def close(self):
        self.closed = True


def test_still_camera_fixes_the_lens_and_reports_the_model(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    fake = FakePicam2()
    with StillCamera(lens_dioptre=0.5, exposure_value=-1.0, picam2=fake) as cam:
        shot = cam.capture()
    assert {"ExposureValue": -1.0} in fake.controls
    assert {"AfMode": 0, "LensPosition": 0.5} in fake.controls
    assert shot.model == "imx708" and shot.bgr.shape == (2592, 4608, 3)
    assert shot.metadata["LensPosition"] == 0.5
    assert fake.closed
    assert "12.0 ms" in describe_metadata(shot.metadata)


def test_autofocus_once_locks_where_it_landed(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    fake = FakePicam2()
    cam = StillCamera(autofocus=True, lens_dioptre=None, picam2=fake)
    assert cam.lens_dioptre == 1.7
    assert fake.controls[-1] == {"AfMode": 0, "LensPosition": 1.7}


def test_parse_command_keeps_settings_until_changed():
    s = {}
    assert parse_command("h 0.6", s) == "set" and s["height_m"] == 0.6
    assert parse_command("pos -0.6,-0.5", s) == "set" and s["pos"] == (-0.6, -0.5)
    assert parse_command("note 白い柱", s) == "set" and s["note"] == "白い柱"
    assert parse_command("", s) == "shoot"
    assert parse_command("q", s) == "quit"
    assert parse_command("p x", s).startswith("error")
    assert parse_command("zz 1", s).startswith("error")


def test_save_shot_writes_image_json_and_index(tmp_path):
    from krilly.hal.still_camera import StillShot

    shot = StillShot(bgr=np.zeros((20, 30, 3), np.uint8),
                     metadata={"ExposureTime": 8000, "AnalogueGain": 3.0, "LensPosition": 0.5,
                               "ColourGains": (1.9, 1.6), "Odd": object()}, model="imx708")
    prefix = tmp_path / "t1"
    settings = {"height_m": 0.38, "pitch_deg": 15.0, "azimuth_deg": 45.0, "pos": (-0.6, -0.6),
                "ev": 0.0, "lens_dioptre": 0.5, "floor": "black", "note": ""}
    assert next_index(prefix) == 0
    img = save_shot(prefix, 0, shot, settings, camera_num=1)
    assert img.exists() and next_index(prefix) == 1
    rec = json.loads((tmp_path / "t1_000.json").read_text())
    assert rec["height_m"] == 0.38 and rec["pos"] == [-0.6, -0.6] and rec["camera_num"] == 1
    assert rec["metadata"]["ExposureTime"] == 8000 and isinstance(rec["metadata"]["Odd"], str)
    save_shot(prefix, 1, shot, settings, camera_num=1)
    rows = list(csv.DictReader(open(tmp_path / "t1_index.csv")))
    assert [r["image"] for r in rows] == ["t1_000.png", "t1_001.png"]
    assert rows[0]["pos"] == "-0.6,-0.6" and rows[0]["exposure_ms"] == "8.00"
