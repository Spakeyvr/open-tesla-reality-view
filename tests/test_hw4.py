import csv
import json
import zipfile
from fractions import Fraction

import numpy as np
import pytest
from PIL import Image

from tsplat import __main__ as cli
from tsplat import hw4, ingest, prep, rig, traffic

TS = "2000-01-01_12-00-00"
HEADER = "filename_timestamp,output_frame_index,frame_seq_no,heading_change_deg\n"
SYNC = HEADER + "".join(f"{TS},{i},{seq},-90\n" for i, seq in enumerate([31, 32, 34, 35]))
TELEMETRY = [{"frame_seq_no": seq, "vehicle_speed_mps": 9} for seq in [31, 32, 34, 35]]


def fake_archive(tmp_path, monkeypatch):
    zpath = tmp_path / "drive.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("sync.csv", SYNC)
        for cam in ingest.CAMS:
            z.writestr(f"TeslaCam/RecentClips/{TS}-{cam}.mp4", b"sync")
        z.writestr("source/videos/clip_00/front.mp4", b"wrong")
        z.writestr("scripts/run.sh", "never run this")
        z.writestr("../outside", b"never extract this")
    monkeypatch.setattr(hw4, "probe", lambda path: (Fraction(36), 4, (12, 10)))
    monkeypatch.setattr(hw4.sei, "extract", lambda path: TELEMETRY)
    monkeypatch.setattr(ingest, "duration", lambda path: 4 / 36)
    monkeypatch.setattr(ingest.speed, "clip_speed", lambda *a: None)
    return zpath


def test_import_reads_only_the_shared_exposures(tmp_path, monkeypatch):
    zpath = fake_archive(tmp_path, monkeypatch)
    dest = tmp_path / "drive"
    arr = np.zeros((10, 12), np.uint8)
    arr[-3:] = 255
    mask = tmp_path / "mask.png"
    Image.fromarray(arr).save(mask)
    hw4.import_drive(zpath, dest, mask)
    idx = json.loads((dest / "index.json").read_text())
    assert len(idx) == 1 and len(idx[0]["cams"]) == 6
    assert idx[0]["cams"]["front"] == str(dest / f"RecentClips/{TS}-front.mp4")
    assert len(list(dest.rglob("*.mp4"))) == 6
    assert not (dest / "scripts").exists() and not (tmp_path / "outside").exists()
    np.testing.assert_array_equal(np.array(Image.open(dest / "egomask/back.png")), 255 - arr)
    with pytest.raises(SystemExit, match="already exists"):
        hw4.import_drive(zpath, dest)
    assert (dest / "index.json").exists()


@pytest.mark.parametrize("fail", ["mismatch", "interrupt"])
def test_failed_import_is_atomic(tmp_path, monkeypatch, fail):
    zpath = fake_archive(tmp_path, monkeypatch)
    dest = tmp_path / "drive"

    def fail_one(path):
        if "right_pillar" in path.name:
            if fail == "interrupt":
                raise KeyboardInterrupt
            return TELEMETRY[:-1]
        return TELEMETRY

    monkeypatch.setattr(hw4.sei, "extract", fail_one)
    monkeypatch.setenv("OTRV_SKIP_DOCTOR", "1")
    with pytest.raises(SystemExit) as exc:
        cli.main(["import-hw4", str(zpath), "--data", str(dest)])
    if fail == "interrupt":
        assert exc.value.code == 130
    else:
        assert "SEI sequence" in str(exc.value)
    assert not dest.exists() and not list(tmp_path.glob(".hw4-*"))


@pytest.mark.parametrize("row", ["../../tmp,0,33,1", f"{TS},1,33,1", f"{TS},0,33,nan", f"{TS},0,33,0\n{TS},1,33,0"])
def test_invalid_sync(row):
    with pytest.raises(ValueError):
        hw4.parse_sync((HEADER + row).encode())


def test_motion_uses_elapsed_time_and_selects_video_time(tmp_path):
    doc = hw4.timeline(hw4.parse_sync(SYNC.encode()), TELEMETRY, 36)
    assert doc["gaps"] == [{"before": 32, "after": 34, "missing": 1, "video_index": 2}]
    assert doc["spans"] == [[0, 2], [2, 4]]
    assert doc["distance_m"] == pytest.approx(1.0)
    assert doc["frames"][-1]["x"] == pytest.approx(-1)
    assert doc["frames"][-1]["z"] == pytest.approx(0)
    (tmp_path / hw4.CLOCK).write_text(json.dumps(doc))
    idx = tmp_path / "index.json"
    clips = [{"timestamp": TS}]
    with pytest.raises(SystemExit, match="sequence gap"):
        hw4.window(idx, clips, 0, 4 / 36, 18)
    with pytest.raises(SystemExit, match="align"):
        hw4.window(idx, clips, 0, 2 / 36, 5)
    w = hw4.window(idx, clips, 2 / 36, 2 / 36, 18)
    assert w["frames"][0]["seq"] == 34
    hw4.save_window(tmp_path, w, None, 1)
    with (tmp_path / "exposures.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert rows[0]["frame_seq_no"] == "34" and rows[0]["output_frame_index"] == "2"


def test_exact_extraction_option(tmp_path, monkeypatch):
    args = []
    monkeypatch.setattr(prep, "ff", lambda *a: args.extend(a))
    prep.extract_frames({"front": "x"}, tmp_path, 0, 10, 6, 1152, step=6)
    assert "not(mod(n,6))" in args[args.index("-vf") + 1]
    assert "-fps_mode" in args


def test_last_short_sample_does_not_extend_playback_across_a_cut(tmp_path):
    rows = [dict(stamp=TS, index=i, seq=i + 1, elapsed=i / 36, yaw=0) for i in range(13)]
    clock = {"frames": rows, "fps": 36, "step": 6}
    assert hw4.save_window(tmp_path, clock, None, 3) == 13 / 36
    assert hw4.save_window(tmp_path, clock, {"kept_frames": [1, 2]}, 2) == 7 / 36
    assert json.loads((tmp_path / hw4.CLOCK).read_text())["frames"] == rows[6:]


def test_vehicle_coordinates_and_lens_priors():
    for name in ingest.CAMS:
        rot, p = rig.camera_to_vehicle(name)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-8)
        assert np.linalg.det(rot) == pytest.approx(1)
        if name.startswith("left"):
            assert p[0] < 0 and rot[0, 2] < 0
        if name.startswith("right"):
            assert p[0] > 0 and rot[0, 2] > 0
        if name == "back":
            assert rot[1, 2] > 0.4 and rot[2, 2] < -0.7


def test_mask_uses_instance_and_existing_ego_exclusion(tmp_path):
    base = np.full((10, 10), 255, dtype=np.uint8)
    base[-1, :] = 0
    labels = np.zeros_like(base)
    labels[3, 3] = 2
    for name in ["instances", "masks"]:
        (tmp_path / name / "front").mkdir(parents=True)
    mask = tmp_path / "masks/front/00000.jpg.png"
    Image.fromarray(base).save(mask)
    Image.fromarray(labels).save(tmp_path / "instances/front/00000.png")
    traffic.mask_instances(tmp_path, 1)
    base[2:5, 2:5] = 0
    np.testing.assert_array_equal(np.array(Image.open(mask)), base)
