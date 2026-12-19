"""Synthetic tests of playback, reprojection and the stopped-frame extension."""

import base64
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat import __main__ as cli
from tsplat import actors, backdrop, drive, prep, render, road


def sample(seq=0, speed=0.0, yaw=2.0):
    return {"seq": seq, "stamp": "2000-01-01_12-00-00", "index": seq, "speed": speed, "yaw": yaw}


def test_only_extend_the_last_pose_over_a_real_stop():
    rows = [sample(i) for i in [3, 4, 5, 6, 9, 10, 11, 45]]
    clock = {"fps": 36, "frames": rows}
    src = {"fps": 36, "frames": rows[:4], "step": 2}
    assert [a["seq"] for a in drive.stopped_window(clock, src, 4)["frames"]] == [3, 4, 5, 6, 9, 10, 11, 45]
    with pytest.raises(SystemExit, match="match"):
        drive.stopped_window(clock, src, 5)
    for r in [sample(9, speed=0.15), sample(9, yaw=3.0)]:
        rows[4] = r
        with pytest.raises(SystemExit, match="moves"):
            drive.stopped_window(clock, src, 1)
    assert len(src["frames"]) == 4


def test_camera_sources_only_accept_consecutive_local_frame_numbers():
    with pytest.raises(SystemExit, match="invalid"):
        list(drive.ranges([sample(0), sample(2)]))
    with pytest.raises(SystemExit, match="invalid"):
        list(drive.ranges([{**sample(), "stamp": "../../outside"}]))


def test_playback_time_does_not_skip_on_a_sequence_gap(monkeypatch, tmp_path):
    monkeypatch.setattr(
        drive.sei,
        "extract",
        lambda _: [{"frame_seq_no": i, "gear": "D", "brake_applied": i == 31} for i in (0, 1, 31, 32)],
    )
    rows = [{**sample(i), "index": j} for j, i in enumerate([0, 1, 31, 32])]
    tel = drive.read_telemetry(tmp_path, rows, 36)
    assert [r["seq"] for r in tel] == [0, 1, 31, 32]
    assert tel[2]["t"] == 0.056 and tel[2]["brake"]


def test_breaks_split_object_associations_at_missing_exposures():
    hits = [
        [actors.Hit(i, "front", {}, np.ones(2), np.ones(2), np.ones(3), np.ones(3), np.ones(2), 5)] for i in range(10)
    ]
    assert [len(t) for t in actors.link(hits, 1, 6, {5})] == [5, 5]


def test_constant_vehicle_height_while_a_truck_turns():
    path = {
        "up": [0, -1, 0],
        "metresPerUnit": 1.0,
        "camHeight": 1.5,
        "frames": [{"p": [0, -1.5, i], "t": i} for i in range(8)],
    }
    surface = road.Road(path, np.empty((0, 3)))
    hits = [
        actors.Hit(
            i,
            "front",
            {"class": "truck"},
            np.ones(2),
            np.ones(2) * 92,
            np.array([0.0, 0.0, 20.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([2.0 + i * 0.25, 2.0]),
            18.0,
            4.1,
        )
        for i in range(4)
    ]
    p, size = actors.consistent_size(hits, surface)
    assert np.allclose(size[:, 1], 3.95) and size[0, 0] < size[-1, 0]
    assert np.allclose(p[:, 1], 0) and np.all(p[:, 2] > 34)


def test_backdrop_aligns_to_known_metric_structure():
    rng = np.random.default_rng(42)
    xyz = {}
    d = np.zeros((96, 160), np.float32)
    for k in range(48):
        u, v = 12 + (k % 8) * 18, 12 + (k // 8) * 13
        z = rng.uniform(12, 75)
        xyz[k] = np.array([(u + 0.5 - 80) / 125, (v + 0.5 - 48) / 125, 1]) * z
        d[v, u] = (2 / z - 0.014) / 0.23
    view = SimpleNamespace(pid=list(xyz), R=np.eye(3), t=np.zeros(3))
    inv = backdrop.align_depth(view, (160, 96, 125, 125, 80, 48), xyz, d, 0.5)
    assert inv is not None
    np.testing.assert_allclose(inv[d > 0], 0.23 * d[d > 0] + 0.014, atol=1e-6)
    assert backdrop.align_depth(view, (160, 96, 125, 125, 80, 48), xyz, -d, 0.5) is None


def test_backdrop_depth_is_little_endian_and_masked_views_lose_confidence():
    d = np.full((240, 400), 1 / 35, dtype=np.float32)
    args = (d, (0, 0, 400, 240), "front", 0.5, 750)
    dims, encoded, weight = backdrop.grid(d, d > 0, *args[1:])
    depth = np.frombuffer(base64.b64decode(encoded), dtype="<u2").reshape(dims[::-1])
    assert np.allclose(depth * 0.01 * 0.5, 35, atol=0.25)
    assert np.min(weight) > 0.9
    assert backdrop.grid(d, d < 0, *args[1:])[2].max() == 0


def test_static_camera_does_not_cycle_backdrop_textures():
    xyz = np.array([[0, 0, 0], [0, 0, 2], [0, 0, 2.1], [0, 0, 2.11], [0, 0, 4]])
    samples = list(backdrop.select_indices(xyz, 1, 1))
    assert [i for i, _ in samples] == [0, 1, 4]


def test_optional_texture_manifest_invalidation(tmp_path):
    assert "viewer/backdrop" in prep.STALE_DIRS and "viewer/backdrop.json" in prep.STALE_FILES
    (tmp_path / "backdrop.json").write_text("{}")
    cli.write_viewer_features(tmp_path)
    assert json.loads((tmp_path / "features.json").read_text())["backdrop"]
    opts = render.Options(out=tmp_path / "out.mp4")
    before = render._fingerprint(tmp_path, opts)
    opts.single_pass = True
    assert render._fingerprint(tmp_path, opts) != before
    with pytest.raises(SystemExit, match="single-pass"):
        render.run(tmp_path, b"", render.Options(out=opts.out, single_pass=True, enhance="difix"))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
def test_export_across_clip_boundary_is_exact(tmp_path):
    cam = "front"
    inputs = tmp_path / "RecentClips"
    inputs.mkdir()
    rows = []
    for stamp, color, indices in [
        ("2000-01-01_12-00-00", "red", range(3, 8)),
        ("2000-01-01_12-01-00", "blue", range(4)),
    ]:
        video = inputs / f"{stamp}-{cam}.mp4"
        prep.ff(
            "-f", "lavfi", "-i", f"color={color}:size=80x48:rate=36", "-frames:v", "8", "-c:v", "libx264", str(video)
        )
        rows.extend({"stamp": stamp, "index": i} for i in indices)
    out = tmp_path / "front.mp4"
    drive.export_source(tmp_path, rows, cam, 36, out, 64)
    assert drive.count_frames(out, 36) == 9
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(out), "-vf", "scale=2:2", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    )
    images = np.frombuffer(raw, np.uint8).reshape((9, 4, 3))
    assert np.all(images[:5, :, 0] > 220) and np.all(images[5:, :, 2] > 220)
    drive.export_source(tmp_path, rows, cam, 36, tmp_path / "sample-%05d.jpg", 64, step=3, start_number=8)
    assert sorted(p.stem for p in tmp_path.glob("sample-*.jpg")) == ["sample-00008", "sample-00009", "sample-00010"]


def test_crossing_expands_only_stopped_samples_and_keeps_departure_frame():
    from tsplat import crossing

    path = {"frames": [{"p": [k, 0, 0], "t": k / 6} for k in range(216)]}
    ids, starts = crossing.restore_samples(path, 105, 829, 6, 36)
    assert ids[104:244] == [104] * 140
    assert ids[244] == 105 and ids[-1] == 215
    assert starts[243:245] == [1458, 1459]
    assert len(starts) == len(set(starts)) == 355
    assert path["frames"][244]["t"] == pytest.approx(1459 / 36)
    assert np.all(np.diff([x["t"] for x in path["frames"]]) > 0)


def test_combining_windows_rejects_a_moving_join(tmp_path):
    from tsplat import crossing, hw4, ingest

    approach, departure, held = (tmp_path / s for s in ["a", "d", "h"])
    rows = [sample(i) for i in range(16)]
    for p, r in [(approach, rows[:4]), (departure, rows[8:]), (held, rows[:10])]:
        p.mkdir()
        (p / hw4.CLOCK).write_text(json.dumps({"fps": 36, "step": 2, "frames": r}))
        (p / "meta.json").write_text(json.dumps({"width": 960, "cams": ingest.CAMS, "mask_movers": True, "fps": 18}))
    assert crossing.layout(approach, departure, held)[-1] == 2
    rows[10]["speed"] = 2
    (departure / hw4.CLOCK).write_text(json.dumps({"fps": 36, "step": 2, "frames": rows[8:]}))
    with pytest.raises(SystemExit, match="same stop"):
        crossing.layout(approach, departure, held)
