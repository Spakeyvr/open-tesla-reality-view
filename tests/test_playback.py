"""Small invented scenes and exposure numbers. No model downloads or original drive needed."""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tsplat import __main__ as cli
from tsplat import bundle, hull, hw4, passing, playback, prep, road, serve, signals


def path():
    return {
        "up": [0, -1, 0],
        "camHeight": 1.5,
        "metresPerUnit": 0.5,
        "frames": [{"p": [0, -3, i * 6], "t": i / 2} for i in range(10)],
    }


def test_passing_motion_uses_metres_and_tracks_one_physical_vehicle():
    r = road.Road(path(), np.empty((0, 3)))
    fr, t, s, d = passing.motion(r, [[0, -4, -3], [4, 12, -3]])
    assert len(fr) == 9
    np.testing.assert_allclose(fr[0]["p"], [-6, 0, -8])
    np.testing.assert_allclose(fr[-1]["p"], [-6, 0, 72])
    np.testing.assert_allclose([v["f"] for v in fr], np.tile([0, 0, 1], (len(fr), 1)))

    def overlaps(height, lane, gap):
        photo = {
            "kind": "cutout",
            "frames": [
                {"t": time, "p": r.xyz(x + gap, lane).tolist(), "size": [2, height]}
                for time, x in zip(t, s, strict=True)
            ],
        }
        return passing.same_truck(photo, r, t, s, d, 7)

    assert overlaps(3, -3, 5)
    assert not overlaps(1.7, -3, 5)
    assert not overlaps(3, 0, 5)
    assert not overlaps(3, -3, 24)
    assert not passing.same_truck({"kind": "hull"}, r, t, s, d, 7)
    for keys in [[], [[0, 1, 1], [0, 2, 2]], [[6, 1, 1], [7, 2, 2]], [[0, 1, 1], [1, np.nan, 2]]]:
        with pytest.raises(SystemExit):
            passing.motion(r, keys)


def test_hull_packed_xyz_is_signed_little_endian_and_bounded():
    point = np.array([[-0.95, 0.12, 2.1]])
    raw = base64.b64decode(hull.pack(point, np.uint8([[3, 4, 255]])))
    assert np.frombuffer(raw[:6], dtype="<i2").tolist() == [-950, 120, 2100]
    assert list(raw[6:]) == [3, 4, 255]
    with pytest.raises(ValueError):
        hull.pack(point * 100, np.zeros((1, 3), "uint8"))


def test_hull_radial_surface_and_symmetry_are_finite():
    dims = (64, 32)
    half = np.array([0.92, 0.8, 2.3])
    xyz, normals = hull.surface(np.ones((22, 20, 45)), half, dims)
    assert xyz.shape == normals.shape == (2048, 3)
    assert np.isfinite(xyz).all() and np.isfinite(normals).all()
    assert np.all(np.abs(xyz) <= half + 1e-6)
    assert np.max(xyz[:, 2]) > 2 and np.min(xyz[:, 2]) < -2
    rgb = hull.colours([], xyz, normals, np.array([74, 105, 66]), dims)
    np.testing.assert_array_equal(rgb, np.tile([74, 105, 66], (2048, 1)))


def test_only_overlapping_photos_are_cut_when_a_complete_hull_is_available():
    r = road.Road(path(), np.empty((0, 3)))
    fr = [{"t": t, "p": r.xyz(12.0, 1.0)} for t in r.t]
    photos = hull.without_duplicate({"kind": "cutout", "frames": fr}, r, [1.5, 3], [12, 12], [1, 1], 4)
    assert [[v["t"] for v in item["frames"]] for item in photos] == [[0, 0.5, 1], [3.5, 4, 4.5]]
    already = {"kind": "boxTruck"}
    assert hull.without_duplicate(already, r, [], [], [], 0) == [already]


def test_signal_triangulation_requires_a_real_baseline_in_front_of_the_camera():
    centres = np.array([[0, 0, 0], [1, 0.1, 2], [-1, 0, 3.2]])
    target = np.array([-0.7, -4, 45])
    np.testing.assert_allclose(signals.triangulate(centres, target - centres, 0), target)
    with pytest.raises(ValueError, match="different angles"):
        signals.triangulate(centres, np.tile([0, 0, 1], (3, 1)), 0)
    with pytest.raises(ValueError, match="behind"):
        signals.triangulate(centres, centres - target, 0)


def make_plan(root):
    rows = [{"seq": i, "speed": i / 10} for i in [31, 32, 33, 56, 57, 58, 59, 60]]
    clock = {"fps": 36, "frames": rows, "gaps": [{"video_index": 3, "missing": 22}]}
    plan = [
        dict(name="approach", globalIndex=0, showFrom=0, showUntil=4, title="Approach"),
        dict(name="away", globalIndex=2, showFrom=4, showUntil=8, title="Exit"),
    ]
    for item, chunk in zip(plan, [rows[:6], rows[2:]], strict=True):
        folder = root / item["name"]
        folder.mkdir()
        (folder / hw4.CLOCK).write_text(json.dumps({"fps": 36, "frames": chunk}))
    return plan, clock


def test_rebuild_detects_changes_to_video_or_camera_mask_with_same_clock(tmp_path):
    from tsplat import ingest

    stamp = "2000-01-01_12-00-00"
    rows = [{"stamp": stamp, "index": 0}]
    clips = tmp_path / "RecentClips"
    clips.mkdir()
    for cam in ingest.CAMS:
        (clips / f"{stamp}-{cam}.mp4").write_bytes(b"first")
    before = playback.reconstruction_sources(tmp_path, rows)
    (clips / f"{stamp}-back.mp4").write_bytes(b"other")
    after = playback.reconstruction_sources(tmp_path, rows)
    assert before["back"]["videos"] != after["back"]["videos"]
    assert before["front"] == after["front"]
    (tmp_path / "egomask").mkdir()
    (tmp_path / "egomask/back.png").write_bytes(b"mask")
    masked = playback.reconstruction_sources(tmp_path, rows)
    assert after["back"]["mask"] is None and masked["back"]["mask"]
    assert after["back"]["videos"] == masked["back"]["videos"]


def test_drive_plan_retains_clock_and_local_scene_offsets(tmp_path):
    plan, clock = make_plan(tmp_path)
    assert playback.validate(plan, clock, tmp_path) == 8
    manifest = playback.timeline(plan, clock)
    assert manifest["sequence"][2:4] == [33, 56]
    assert manifest["gaps"] == [{"at": 3, "missing": 22}]
    assert manifest["chapters"][1] == {"begin": 4, "end": 8, "offset": 2, "title": "02 · Exit", "scene": "scenes/away"}
    playback.write_player(tmp_path, manifest)
    assert (tmp_path / "drive.json").is_file()
    assert (tmp_path / "drive.js").read_bytes() == cli.viewer_file("drive.js").read_bytes()
    assert b"drive.css" in (tmp_path / "index.html").read_bytes()
    bundle.launcher(tmp_path, "Drive", playback.GUIDE)
    assert (tmp_path / "Open Drive.command").stat().st_mode & 0o111
    assert b"127.0.0.1" in (tmp_path / "replay.py").read_bytes()


@pytest.mark.parametrize(
    "bad",
    [
        dict(name="../outside"),
        dict(name="approach"),
        dict(showFrom=3),
        dict(showFrom=5),
        dict(globalIndex=3),
        dict(globalIndex=1),
        dict(n=5),
        dict(showUntil=7),
        dict(showUntil=9),
    ],
)
def test_bad_plan_fails_before_assembly(tmp_path, bad):
    plan, clock = make_plan(tmp_path)
    plan[1].update(bad)
    with pytest.raises(SystemExit):
        playback.validate(plan, clock, tmp_path)


def test_clock_preserves_every_camera_observation(tmp_path):
    plan, clock = make_plan(tmp_path)
    clock["frames"][7]["seq"] = 1930
    with pytest.raises(SystemExit, match="different exposures"):
        playback.validate(plan, clock, tmp_path)


def test_cancelled_video_ranges_are_quiet_but_other_server_errors_are_reported(monkeypatch):
    logs = []
    monkeypatch.setattr(serve.http.server.ThreadingHTTPServer, "handle_error", lambda *a: logs.append(a))
    server = serve.Server.__new__(serve.Server)
    for error in (BrokenPipeError(), ConnectionResetError(), ConnectionAbortedError(), RuntimeError()):
        try:
            raise error
        except Exception:
            server.handle_error(None, ("127.0.0.1", 1))
    assert len(logs) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
def test_lossless_chapter_join_at_non_integral_second_boundaries(tmp_path):
    plan = []
    start = 0
    for name, color, count in [("a", "red", 13), ("b", "blue", 22), ("c", "red", 18)]:
        prep.ff(
            "-f",
            "lavfi",
            "-i",
            f"color={color}:size=80x48:rate=36",
            "-frames:v",
            str(count),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(tmp_path / f"{name}.mp4"),
        )
        plan.append(dict(name=name, showFrom=start, showUntil=start + count))
        start += count
    out = tmp_path / "all.mp4"
    plan[1]["title"] = "Exit #2; north = west \\ turn"
    playback.join(plan, tmp_path, 36, out, credit="Example drive")
    description = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", str(out)])
    )
    chapters = description["chapters"]
    assert description["format"]["tags"]["comment"] == "Example drive"
    assert [c["tags"]["title"] for c in chapters] == ["a", plan[1]["title"], "c"]
    assert [float(c["start_time"]) for c in chapters] == pytest.approx([0, 13 / 36, 35 / 36], abs=0.001)
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(out), "-vf", "scale=2:2", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    )
    images = np.frombuffer(raw, np.uint8).reshape((53, 4, 3))
    assert np.all(images[:13, :, 0] > 220) and np.all(images[13:35, :, 2] > 220) and np.all(images[35:, :, 0] > 220)
    plan[-1]["showUntil"] += 1
    with pytest.raises(SystemExit, match="expected 19"):
        playback.join(plan, tmp_path, 36, tmp_path / "bad.mp4")
    with pytest.raises(SystemExit):
        playback.join([{"name": "../outside"}], tmp_path, 36, tmp_path / "bad.mp4")


def test_preview_reuse_checks_source_and_cache_bytes(tmp_path, monkeypatch):
    cache = tmp_path / "feeds"
    clips = tmp_path / "RecentClips"
    clips.mkdir()
    stamp = "2000-01-01_12-00-00"
    row = {"index": 0, "stamp": stamp}
    (tmp_path / hw4.CLOCK).write_text(json.dumps({"frames": [row], "fps": 36}))
    src = clips / f"{stamp}-front.mp4"
    src.write_bytes(b"first")
    monkeypatch.setattr(playback.ingest, "CAMS", ["front"])
    monkeypatch.setattr(playback.drive, "count_frames", lambda *args: 1)
    jobs = []

    def export(data, rows, cam, fps, dest, width):
        jobs.append(src.read_bytes())
        dest.write_bytes(jobs[-1])

    monkeypatch.setattr(playback.drive, "export_source", export)
    playback.cameras(tmp_path, cache)
    playback.cameras(tmp_path, cache)
    assert jobs == [b"first"]
    src.write_bytes(b"other")
    playback.cameras(tmp_path, cache)
    (cache / "front.mp4").write_bytes(b"wrong")
    playback.cameras(tmp_path, cache)
    assert jobs == [b"first", b"other", b"other"]
    (cache / "front.json").unlink()
    with pytest.raises(SystemExit, match="preview cache record"):
        playback.cameras(tmp_path, cache)


def test_full_drive_comparison_uses_import_clock_without_a_run():
    args = cli.build_parser().parse_args(["compare", "--video", "full.mp4", "--out", "pair.mp4"])
    assert args.name is None and args.start == 0


def test_interactive_camera_and_telemetry_order_before_assembly(tmp_path, monkeypatch):
    scene = tmp_path / "viewer"
    (scene / "cams").mkdir(parents=True)
    rows = [{"seq": 114}, {"seq": 117}]
    (scene / "scene.ply").write_bytes(b"ply")
    path = {"cams": list(playback.ingest.CAMS), "dur": 2 / 36}
    (scene / "path.json").write_text(json.dumps(path))
    (scene / "telemetry.json").write_text(json.dumps(rows[::-1]))
    with pytest.raises(SystemExit, match="interactive telemetry"):
        playback.check_scene(scene, rows, 36)
    (scene / "telemetry.json").write_text(json.dumps(rows))
    with pytest.raises(SystemExit, match="truncated camera"):
        playback.check_scene(scene, rows, 36)
    for cam in path["cams"]:
        (scene / f"cams/{cam}.mp4").touch()
    checked = []
    monkeypatch.setattr(playback.drive, "count_frames", lambda *args: 2)
    monkeypatch.setattr(playback, "check_times", lambda video, hz, n: checked.append((video.stem, hz, n)))
    playback.check_scene(scene, rows, 36)
    assert checked == [(cam, 36, 2) for cam in path["cams"]]
    (scene / "path.json").write_text(json.dumps({**path, "dur": 1 / 6}))
    with pytest.raises(SystemExit, match="duration"):
        playback.check_scene(scene, rows, 36)


def test_sample_plan_linked_annotations():
    examples = Path(__file__).resolve().parents[1] / "examples"
    doc = json.loads((examples / "hw4-drive.json").read_text())
    plan = doc["chapters"]
    assert plan[0]["showFrom"] == 0 and plan[-1]["showUntil"] == 10655
    assert all(a["showUntil"] == b["showFrom"] for a, b in zip(plan, plan[1:], strict=False))
    passing_doc = json.loads((examples / "hw4-passing.json").read_text())
    names = {e["name"] for e in plan}
    assert passing_doc["source"] in names and passing_doc["segments"].keys() <= names
    assert all(e["globalIndex"] <= e["showFrom"] < e["showUntil"] <= e["globalIndex"] + e["n"] for e in plan)
    assert (
        json.loads((examples / "hw4-queue.json").read_text())["samples"]
        == json.loads((examples / "hw4-lights.json").read_text())["samples"]
        == 355
    )


def test_measured_light_plane_corrects_ghosts_only_near_the_crossbar():
    before = np.full((31, 61), 18000, dtype="<u2")
    frame = {
        "c": [0, 0, 0],
        "R": np.eye(3).ravel(),
        "frustum": [-0.6, -0.3, 0.6, 0.3],
        "dims": [61, 31],
        "depth": base64.b64encode(before.tobytes()).decode("ascii"),
    }
    lamps = np.array([[-5.0, 0, 60], [1.0, 0, 60]])
    result = signals.anchor_beam(frame, lamps, 1)
    after = np.frombuffer(base64.b64decode(result), "<u2").reshape(before.shape)
    assert after[15, 30] == 6000 and after[15, 12] == 18000 and after[6, 30] == 18000
    assert signals.anchor_beam(frame, -lamps, 1) is None
    assert signals.anchor_beam(frame, lamps[:1], 1) is None
    front = lamps / 2
    both = signals.beam_depth(frame, [(lamps, (0, 0)), (front, (0, 0))], 1)
    assert np.frombuffer(base64.b64decode(both), "<u2").reshape(before.shape)[15, 30] == 3000
    assert base64.b64decode(frame["depth"]) == before.tobytes()
    assert signals.beam_depth(frame, [(-front, (0, 0))], 1) is None


def test_signal_observations_require_complete_marks_in_known_views():
    from types import SimpleNamespace

    view = SimpleNamespace(camera=SimpleNamespace(width=960, height=622))
    scene = SimpleNamespace(find_image_with_name=lambda name: view)
    marks = {"anchor": 0, "centres": [[0, 50, 20], [1, 25, 30]]}
    views, anchor, xy = signals.observations(scene, [2, 4], marks, [960, 622])
    assert views == [view, view] and anchor == 0 and xy.shape == (2, 1, 2)
    for bad in ([1, 25], [0, 23, 45], [1, 960, 30], [2, 100, 50], [1, 20, np.nan]):
        with pytest.raises(SystemExit):
            signals.observations(scene, [2, 4], {"anchor": 0, "centres": [marks["centres"][0], bad]}, [960, 622])


def test_sample_recipe_uses_valid_commands_and_exact_visible_intervals(tmp_path):
    import shlex
    import sys

    examples = Path(__file__).resolve().parents[1] / "examples"
    commands = subprocess.check_output(
        [sys.executable, str(examples / "rebuild_hw4.py")], cwd=tmp_path, text=True
    ).splitlines()
    assert not list(tmp_path.iterdir())
    parser = cli.build_parser()
    args = [parser.parse_args(shlex.split(line)[1:]) for line in commands]
    plan = json.loads((examples / "hw4-drive.json").read_text())["chapters"]
    movies = [a for a in args if getattr(a, "single_pass", False)]
    assert len(movies) == len(plan)
    for row, movie in zip(plan, movies, strict=True):
        assert movie.name == row["name"] and movie.fps == 36
        assert movie.start * 36 + row["globalIndex"] == pytest.approx(row["showFrom"])
        assert movie.end * 36 + row["globalIndex"] == pytest.approx(row["showUntil"])
    assert commands[-1].startswith("otrv drive ")
    assert {a.name for a in args if getattr(a, "panels", None)} == {"detail", "signal", "road05b"}


def test_slope_for_a_bridge_uses_the_local_camera_path():
    from tsplat import horizon

    p = path()
    xyz = np.array([[0, -3 - k * 0.3, 6 * k] for k in range(10)])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=-1) * p["metresPerUnit"])]
    up, height = horizon.local_surface(p, s, xyz, np.array(p["up"]), dict(s=s[4], c=xyz[4]))
    assert height == pytest.approx(1.5)
    assert abs(up @ (xyz[8] - xyz[1])) < 1e-6


def test_sky_tint_matches_channels_preserves_detail_and_leaves_ground_alone():
    pytest.importorskip("cv2")
    from tsplat import horizon

    view = {"R": np.eye(3).ravel(), "frustum": [-0.5, -0.3, 0.5, 0.3]}
    up = np.array([0, -1.0, 0])
    image = np.full((144, 288, 3), 140, np.uint8)
    image[:, 143:145] -= 40
    sky = np.ones(image.shape[:2], "f")
    corrected = horizon.match_sky(image, sky, view, up, [0.65, 0.6, 0.55])
    assert corrected[30, 50, 2] > corrected[30, 50, 1] > corrected[30, 50, 0]
    assert int(corrected[30, 142, 1]) - int(corrected[30, 143, 1]) >= 39
    np.testing.assert_array_equal(corrected[90:], image[90:])
    dark = image // 4
    np.testing.assert_array_equal(horizon.match_sky(dark, sky * 0, view, up, [0.6] * 3), dark)
    np.testing.assert_array_equal(horizon.match_sky(image, sky, view, up, None), image)


def test_reprojected_horizon_never_reintroduces_a_masked_vehicle():
    pytest.importorskip("cv2")
    from tsplat import horizon

    depth = np.full((17, 31), 7000, "<u2")
    frame = {
        "dims": [31, 17],
        "frustum": [-0.4, -0.23, 0.4, 0.14],
        "R": np.eye(3).ravel(),
        "depth": base64.b64encode(depth.tobytes()).decode("ascii"),
    }
    keep = np.ones((170, 310), "f")
    keep[10:150, 41:78] = 0
    inv = horizon.regularize(frame, "front", np.zeros_like(keep), np.array([0, -1.0, 0]), 1.5, 1)
    assert np.isfinite(inv).all() and (inv > 0).all()
    assert inv[-1, 15] > inv[0, 15]
    for cam in ["front", "left_pillar", "right_pillar"]:
        alpha = horizon.alpha(keep, inv, cam, 1)
        assert not np.any(alpha[keep == 0])
        assert alpha.max() > 200 and not np.any(alpha[:, 0])
