"""Regression checks for a camera-independent, metric drive with no source-video layer."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tsplat.reality import capture, chase, landmarks, reconstruct, survey, world
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import flat, lenses
from tsplat.reality.motion import START, Motion
from tsplat.reality.recording import Recording


def synthetic(n=240, step=1.5, cut=None):
    s = np.arange(n) * step
    rec = Recording([], Fraction(36), np.arange(n) / 36, np.arange(n) == 0, [{}] * n, np.zeros(n, int))
    if cut is not None:
        rec.cut[cut] = True
    motion = Motion(flat(0, s), np.zeros(n), np.full(n, step * 36), abs(s), START.copy(), {})
    motion.basis = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    return rec, motion


@pytest.mark.parametrize("camera", sorted(lenses()))
def test_recording_lens_reprojects_bearings(camera):
    lens = lenses()[camera]
    size = (1280, 828)
    coords = np.array([[0.18, 0.18], [0.76, 0.16], [0.26, 0.87], [0.85, 0.79], [0.5, 0.5]]) * size
    rays = lens.rays(coords, size)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1.0, atol=1e-10)
    np.testing.assert_allclose(lens.project(lens.centre + 7 * rays, size), coords, atol=1e-5)


def test_world_point_returns_to_its_footprint_with_steering():
    angles = np.linspace(-2, 2, 70)
    pose = Motion(flat(np.sin(angles), np.cos(angles)), angles, None, None, None, {})
    indices = np.arange(len(angles))
    xyz = flat(-4.2, np.linspace(13, -10, len(angles)))
    np.testing.assert_allclose(pose.relative(pose.to_world(xyz, indices), indices), xyz, atol=1e-12)


def test_landmarks_are_metric_and_independent_of_chase_position():
    lens = survey.Pinhole(780, 450, 480.0)
    axis = np.diag([1, -1, -1])
    first = survey.Shot("front_000000000", 0, lens, axis, np.array([0, 1.4, 0]))
    second = survey.Shot("front_000000018", 18, lens, axis, np.array([1.3, 1.4, -5]))
    # The last two measurements have insufficient parallax or excessive range.
    features = np.array([[-6, 2, -13], [3, 0, -20], [3, 5, -20], [-12, 4, -84], [12, 4, -84], [4, 4, -900]])

    def observe(shot):
        return lens.uv((features - shot.centre) @ shot.axis)

    xyz, ok = landmarks.triangulate(first, second, observe(first), observe(second))
    assert ok.tolist() == [True, True, True, True, False, False]
    np.testing.assert_allclose(xyz[ok], features[ok], atol=1e-7)
    # A translated virtual camera sees greater parallax at the nearer landmark.
    close, far = xyz[[0, 3]]
    delta = lens.uv(np.array([close, far]) @ axis) - lens.uv((np.array([close, far]) - [2, 0, 0]) @ axis)
    assert delta[0, 0] > 6 * delta[1, 0] > 0
    assert not landmarks.triangulate(first, first, observe(first), observe(first))[1].any()


def test_colmap_transform_preserves_pillar_ray_and_camera_centre(monkeypatch):
    _, m = synthetic()
    i = 8
    m.basis[i] = Rotation.from_euler("YXZ", [0.4, -0.06, 0.02]).as_matrix()
    monkeypatch.setattr(survey, "pinhole", lambda name: survey.Pinhole(120, 64, 74))
    rect = survey.Rectify("left_pillar", lenses(START)["left_pillar"], (1280, 828))
    pose = rect.pose(m, i, m.pos[5])
    row = pose.info(102, 3).split()
    assert row[0] == "102" and row[-2:] == ["3", "left_pillar/left_pillar_000000008.jpg"]
    r = Rotation.from_quat(np.array(row[1:5], float)[[1, 2, 3, 0]]).as_matrix()
    t = np.array(row[5:8], float)
    np.testing.assert_allclose(r @ pose.centre + t, 0, atol=1e-9)
    ray = np.array([0.3, 0.13, 1.0])
    landmark = pose.centre + pose.axis @ ray * 13.0
    np.testing.assert_allclose(r @ landmark + t, ray * 13.0, atol=1e-9)


def test_survey_layout_resolves_traffic_masks_and_skips_duplicate_stops(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    rec, m = synthetic(n=10, step=0)
    sensor = SimpleNamespace(size=(320, 208), fps=rec.fps)
    rec.locate = lambda i, name: (sensor, i) if name == "front" else (None, -1)
    monkeypatch.setattr(survey, "pinhole", lambda name: survey.Pinhole(120, 64, 140))
    pixels = np.random.default_rng(42).integers(50, 180, size=(208, 320, 3), dtype=np.uint8)
    monkeypatch.setattr(survey.Reader, "frame", lambda self, stream, i: pixels)
    monkeypatch.setattr(survey, "sky_mask", lambda bgr, mask: np.zeros(mask.shape, bool))
    car = np.full((60, 60), 255, np.uint8)
    png = cv2.imencode(".png", car)[1].tobytes()
    obs = Observation(0, "front", 2, 0.95, np.array([130, 74, 190, 134]), sensor.size, np.zeros(3), png)
    shots, _ = survey.gather(tmp_path, rec, m, survey.Masks([obs]), rec.span(), m.pos[0])
    assert list(shots) == ["front"] and len(shots["front"]) == 1
    shot = shots["front"][0]
    image = tmp_path / "images" / shot.filename
    # This is the mask lookup of the pinned Brush release. The image must be
    # one directory deeper or the trainer silently bakes traffic into the map.
    mask_path = image.parent.parent / "masks" / (image.stem + ".png")
    assert image.is_file() and mask_path.is_file()
    mask = cv2.imread(str(mask_path), 0)
    assert mask[32, 60] == 0 and mask[32, 23] == 255
    assert shot.filename in (tmp_path / "sparse" / "images.txt").read_text()


@pytest.mark.parametrize("step", [-0.5, 0.5])
def test_chase_ignores_suspension_pitch_and_roll_while_following_grade(step):
    rec, m = synthetic(step=step)
    m.pos[:, 1] = 0.05 * m.pos[:, 2]
    m.basis[:] = Rotation.from_euler(
        "XZ", np.column_stack((np.sin(rec.time * 14), np.cos(rec.time * 23))) * 0.04
    ).as_matrix()
    saved = m.basis.copy()
    rows = np.array(world.route(rec, m, rec.span()))
    forward = Rotation.from_quat(rows[:, 15:19]).apply([0, 0, -1])
    expected = np.tile([0, 0.05, -1], (len(rows), 1)) / np.hypot(1, 0.05)
    np.testing.assert_allclose(forward, expected, atol=2e-7)
    np.testing.assert_array_equal(m.basis, saved)
    np.testing.assert_array_equal(np.array(world.route(rec, m, range(75, 96))), rows[75:96])
    assert np.ptp(rows[:, 3:7], axis=0).max() > 0.01


def test_chase_does_not_move_at_a_stop_or_interpolate_through_a_cut():
    rec, m = synthetic(cut=120)
    m.angle[120:] = np.pi / 2
    m.angle[37:85] = np.linspace(0.01, 0.6, 48)
    m.distance[35:90] = m.distance[35]
    m.pos[35:90] = m.pos[35]
    q = chase.rotations(rec, m, rec.span())
    np.testing.assert_allclose(np.diff(q[35:90], axis=0), 0)
    np.testing.assert_allclose(Rotation.from_quat(q[119:121]).apply([0, 0, -1]), [[0, 0, -1], [1, 0, 0]], atol=1e-7)
    still, static = synthetic(n=1, step=0)
    np.testing.assert_allclose(chase.rotations(still, static, range(1)), [[0, 0, 0, 1]])


def test_fixed_tile_ownership_with_overlapping_survey_and_cuts():
    rec, m = synthetic(n=3201, step=1, cut=1650)
    regions = list(reconstruct.regions(rec, m, rec.span()))
    assert [i for region in regions for i in region.core] == list(rec.span())
    for item in regions:
        assert item.support.start <= item.core.start < item.core.stop <= item.support.stop
        assert item.support.stop <= 1650 or item.support.start >= 1650
    for a, b in zip(regions, regions[1:], strict=False):
        if a.group == b.group:
            assert a.support.stop > b.support.start
            assert a.bounds[1] == b.bounds[0]
    crop = list(reconstruct.regions(rec, m, range(801, 893)))
    assert crop and all(item in regions for item in crop) and len(crop) < len(regions)
    # A distant tree still visible in the chase view belongs to the region
    # where the cameras eventually passed it, even in a short export.
    assert any(893 + 410 in item.core for item in crop)
    assert any(801 - 410 in item.core for item in crop)
    assert all(item.core.stop <= 1650 for item in crop)
    assert list(reconstruct.regions(rec, m, range(1723, 1902)))[0].group == 0


def test_signs_belong_to_visible_trips_including_donors_outside_the_trim():
    rec, _ = synthetic(n=240)
    rec.cut[[80, 160]] = True
    panels = [dict(frame=i) for i in [31, 81, 153, 170, 212]]
    out = reconstruct.group_panels(panels, rec, range(125, 196))
    assert [(p["frame"], p["group"]) for p in out] == [(81, 0), (153, 0), (170, 1), (212, 1)]


def test_fixed_cloud_covariance_and_binary_format():
    q = Rotation.from_euler("y", [90], degrees=True).as_quat()
    packed = world.pack([[5, 3, -9]], np.array([[2.0, 0.5, 1.0]]), q, [[1.0, 0.0, 0.5]], [0.8])
    assert packed.nbytes == 32
    np.testing.assert_allclose(packed[0, :3].view("<f4"), [5, 3, -9])
    np.testing.assert_array_equal(packed[0, 3:4].view(np.uint8), [255, 0, 128, 204])
    np.testing.assert_allclose(packed[0, 4:7].view("<f2"), [1, 0, 0, 0.25, 0, 4], atol=1e-6)


def test_static_map_does_not_overwrite_changing_lights():
    head = dict(xyz=[0, 5, -40], normal=[0, 0, 1], spacing=0.4)
    points = np.array([[0, 5.4, -40], [0, 4.6, -40], [0.2, 5.0, -38], [0.9, 5, -40], [0, 0, -40], [0, 5, -10]])
    assert world.signal_mask(points, [head]).tolist() == [False, False, False, True, True, True]
    assert world.signal_mask(points, []).all()


def test_scene_is_self_contained_and_does_not_ship_camera_footage(tmp_path):
    rec, m = synthetic(n=3)
    body = world.manifest(tmp_path, rec, m, rec.span(), [], [], {"tracks": []}, [102, 103, 104])
    capture.install(tmp_path)
    assert len(body["route"]) == 3
    assert {p.name for p in tmp_path.iterdir()} >= {"scene.json", "world.js", "cloud.js", "car.js", "index.html"}
    assert (tmp_path / "Open Reality.command").stat().st_mode & 0o100
    assert all(Path(name).suffix not in {".mp4", ".mov"} for name, _ in capture.scripts())
    for script in ("world.js", "cloud.js", "path.js", "road-users.js"):
        js = (tmp_path / script).read_text()
        assert "VideoTexture" not in js and ".mp4" not in js


def test_repeat_geometry_cache_requires_matching_payload(tmp_path):
    import json

    from tsplat.reality.export import file_hash

    model = tmp_path / "model.ply"
    model.write_bytes(b"geometry-v1")
    info = {"sha256": file_hash(model)}
    (tmp_path / "survey.json").write_text(json.dumps(info))
    assert reconstruct.read_checkpoint(tmp_path) == (model, info)
    model.write_bytes(b"geometry-v2")
    assert reconstruct.read_checkpoint(tmp_path) is None
    (tmp_path / "survey.json").write_bytes(b"unfinished\n{")
    assert reconstruct.read_checkpoint(tmp_path) is None


def test_cached_terrain_resumes_and_rejects_partial_or_wrong_textures(tmp_path):
    pytest.importorskip("cv2")
    folder, cache = tmp_path / "scene", tmp_path / "cache"
    folder.mkdir()
    tile = (np.eye(3), np.array([[0, 1, 2]]), np.zeros((3, 2)), np.zeros((320, 320, 3), "u1"))
    runs = []

    def interrupted():
        yield tile
        raise KeyboardInterrupt

    def rebuild():
        runs.append(True)
        yield tile

    with pytest.raises(KeyboardInterrupt):
        list(reconstruct.road_tiles(cache, folder, "a", interrupted))
    assert not list(folder.iterdir()) and reconstruct._tiles(cache) is None
    tiles = list(reconstruct.road_tiles(cache, folder, "b", rebuild))
    assert tiles == [dict(mesh="b-0.mesh", texture="b-0.jpg", vertices=3, indices=3)]
    list(reconstruct.road_tiles(cache, folder, "c", rebuild))
    assert len(runs) == 1
    assert (folder / "b-0.jpg").read_bytes() == (folder / "c-0.jpg").read_bytes()
    (cache / "0.jpg").write_bytes(b"bad")
    assert reconstruct._tiles(cache) is None
    list(reconstruct.road_tiles(cache, folder, "d", rebuild))
    assert len(runs) == 2
    assert (folder / "d-0.jpg").read_bytes() == (folder / "c-0.jpg").read_bytes()


def test_geometry_cache_is_sensitive_to_masks_and_sensor_alignment(tmp_path):
    rec, m = synthetic()
    trainer = tmp_path / "trainer"
    trainer.write_bytes(b"test")
    obs = Observation(0, "back", 2, 0.94, np.array([4, 5, 12, 14]), (64, 32), np.zeros(3), b"a")

    def keys():
        return reconstruct.builder_key(rec, m, [obs], trainer, 550, 12.0), reconstruct.terrain_key(rec, m, [obs])

    a = keys()
    obs.mask_png = b"b"
    b = keys()
    assert a[0] != b[0] and a[1] != b[1]
    trainer.write_bytes(b"new")
    c = keys()
    assert c[0] != b[0] and c[1] == b[1]
    m.align[1] += 0.1
    d = keys()
    assert c[0] != d[0] and c[1] != d[1]


def test_travel_is_signed_and_timing_survives_seeks_and_cuts():
    rec, m = synthetic(n=128, step=0.1, cut=38)
    rec.meta = [{"gear_state": 1 if i < 80 else 2} for i in range(len(rec.time))]
    for i in range(10, 70):
        rec.meta[i]["blinker_on_left"] = True
    for i in [*range(76, 84), *range(92, 102)]:
        rec.meta[i]["blinker_on_right"] = True
    rec.meta[80]["brake_applied"] = True
    rec.meta[5]["steering_wheel_angle"] = float("nan")
    m.speed[80:] *= -1
    all_rows = np.asarray(world.route(rec, m, rec.span()))
    travel, starts, blink, reverse = all_rows[:, 19:].T
    np.testing.assert_array_equal(all_rows[28:115], world.route(rec, m, range(28, 115)))
    np.testing.assert_allclose(np.diff(travel[:38]), 0.1)
    np.testing.assert_allclose(np.diff(travel[80:]), -0.1)
    assert travel[38] == travel[37] and travel[-1] < travel[80]
    assert reverse[80] == all_rows[80, 10] == 1 and reverse[79] == 0
    assert starts[[15, 41, 81, 95]].tolist() == [10, 38, 76, 92]
    assert all(blink[10:70]) and not any(blink[70:])
    assert np.isfinite(all_rows).all()


def test_model_assets_are_optional_local_and_part_of_the_export(tmp_path, monkeypatch):
    folder, src = tmp_path / "out", tmp_path / "trusted"
    folder.mkdir()
    src.mkdir()
    rec, m = synthetic(n=2)
    monkeypatch.setenv("OTRV_MODEL_Y", str(src))
    with pytest.raises(ValueError, match="ModelY.glb"):
        capture.model_directory()
    (src / "ModelY.glb").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="ModelYController.js"):
        capture.model_directory()
    (src / "ModelYController.js").write_bytes(b"export const createModelY = null;")
    assert world.manifest(folder, rec, m, rec.span(), [], [], {"tracks": []}, [82] * 3)["ego"] == "ModelY"
    capture.install(folder)
    for name in capture.MODEL_FILES:
        assert (folder / "models" / name).read_bytes() == (src / name).read_bytes()
    for name in capture.MODEL_VIEWER:
        assert (folder / name).is_file()
    # The source inputs are never a search path for executable code.
    monkeypatch.setattr(capture, "model_directory", lambda: None)
    assert world.manifest(folder, rec, m, rec.span(), [], [], {"tracks": []}, [82] * 3)["ego"] == "builtin"
    assert not any(name.startswith("models/") for name, _ in capture.scripts())


def test_resume_world_tracks_validates_motion_and_observations(tmp_path, monkeypatch):
    from tsplat.reality import track_cache, tracking

    rec, m = synthetic(n=8)
    hit = Observation(3, "left_pillar", 2, 0.9, np.array([4, 5, 12, 14]), (64, 32), np.zeros(3), b"a")
    sample = tracking.Track(
        12, 2, np.array([2.0, 1.8, 5.1]), 2, flat(3, np.arange(4)), np.arange(4) * 0.05, np.ones(4), [hit], True
    )
    calls = []

    def solve(rec, m, observations, span, *, world):
        assert world
        calls.append(span)
        return [sample]

    monkeypatch.setattr(tracking, "solve", solve)

    def retrieve():
        return track_cache.solve(rec, m, [hit], rec.span(), tmp_path)[0]

    assert retrieve() is sample
    replica = retrieve()
    assert len(calls) == 1
    assert replica.uid == 12 and replica.observations[0] is hit and replica.roof_only
    np.testing.assert_array_equal(replica.centres, sample.centres)
    np.testing.assert_array_equal(replica.angles, sample.angles)
    path = next((tmp_path / "tracks").glob("*.npz"))
    path.write_bytes(b"unfinished")
    assert retrieve() is sample
    hit.score = 0.7
    assert retrieve() is sample
    m.angle[-1] += 0.001
    assert retrieve() is sample
    hit.mask_png = b"changed"
    assert retrieve() is sample
    assert len(calls) == 5
    assert track_cache.load(path, [], rec.span()) is None
    track_cache.save(path, [], [])
    assert track_cache.load(path, [], rec.span()) == []
