"""Synthetic tests for the HW4 overlays. The source drive and a GPU are never needed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat import __main__ as cli
from tsplat import actors, boxtruck, bundle, compare, hw4, render, rig, road


def straight(points=()):
    path = {
        "up": [0, -1, 0],
        "metresPerUnit": 0.5,
        "camHeight": 1.5,
        "frames": [{"p": [0, -3, 2 * t], "t": t / 6} for t in range(13)],
    }
    return road.Road(path, np.array(points, float))


def test_road_matches_metric_axes_and_continuous_tiles():
    model = straight()
    positions = model.xyz(np.array([-3, 5, 12, 14]), [3, 0, -2, 0])
    np.testing.assert_allclose(positions, [[6, 0, -6], [0, 0, 10], [-4, 0, 24], [0, 0, 28]], atol=1e-6)
    s, side, h = model.local(positions)
    np.testing.assert_allclose(s, [-3, 5, 12, 14], atol=1e-6)
    np.testing.assert_allclose(side, [3, 0, -2, 0], atol=1e-6)
    np.testing.assert_allclose(h, 0, atol=1e-6)
    a = model.grid(0, 6, 4, 2)
    b = model.grid(6, 6, 4, 2)
    np.testing.assert_allclose(a[-1], b[0])
    assert np.isfinite(a).all()


def test_surface_ignores_buildings_and_picks_up_camber():
    p = [(x, -0.02 * x, z) for x in range(-10, 11) for z in range(25)]
    p += [(x, -3, z) for x in range(-10, 11) for z in range(25)]
    model = straight(p)
    assert model.xyz(6, 3)[1] < -0.08
    assert model.xyz(6, -3)[1] > 0.08


def test_projection_rejects_points_outside_image_or_behind_camera():
    view = SimpleNamespace(centre=np.zeros(3), R=np.eye(3))
    xyz = np.float32([[0, 0, 4], [0, 0, -3], [12, 0, 1], [0, 0, 50]])
    u, v, w = road.project(xyz, view, (600, 400, 320, 320, 300, 200), 1)
    assert (u[0], v[0]) == (299.5, 199.5)
    assert w[0] > 0
    np.testing.assert_array_equal(w[1:], 0)


def test_lost_target_is_not_extrapolated_across_the_drive():
    model = straight()
    image = SimpleNamespace(
        camera=SimpleNamespace(width=600),
        projection_center=lambda: np.zeros(3),
        cam_from_world=lambda: SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: np.eye(3))),
    )
    with pytest.raises(ValueError, match="insufficient matches"):
        boxtruck.fit(model, [image] * 13, np.full((13, 4, 2), np.nan), np.empty((13, 4)), {})


def test_fit_straight_truck_from_calibrated_rear_panel():
    model = straight()

    class Camera:
        width = 1152

        @staticmethod
        def cam_from_img(uv):
            return (uv - [576, 373]) / 1000

        @staticmethod
        def img_from_cam(xyz):
            return xyz[:, :2] / xyz[:, 2:] * 1000 + [576, 373]

    centres = np.array([[0, -3, i * 2.0] for i in range(13)])
    images = [
        SimpleNamespace(
            camera=Camera(),
            projection_center=lambda c=c: c,
            cam_from_world=lambda: SimpleNamespace(rotation=SimpleNamespace(matrix=lambda: np.eye(3))),
        )
        for c in centres
    ]
    cfg = {"height": 3, "sill": 0.8, "width": 2.4, "boxLength": 4.8, "rearAxle": 1.5}
    face = np.array([[-2.4, -3, 24], [2.4, -3, 24], [2.4, 1.4, 24], [-2.4, 1.4, 24]])
    observed = np.tile(Camera.img_from_cam(face)[None], (13, 1, 1))
    boxes = np.tile([476, 248, 676, 498], (13, 1))
    observed[6] = np.nan
    frames, stats, _ = boxtruck.fit(model, images, observed, boxes, cfg)
    assert stats["observedFrames"] == 12 and stats["centreResidualMedianPx"] < 0.01
    np.testing.assert_allclose([r["p"][2] for r in frames], centres[:, 2] + 24, atol=0.01)


def test_renderer_invalidates_caches_when_an_input_texture_changes(tmp_path):
    tmp_path.joinpath("road").mkdir()
    tile = tmp_path / "road/000.webp"
    tile.write_bytes(b"first")
    (tmp_path / "road.json").write_text("{}")
    cli.write_viewer_features(tmp_path)
    assert json.loads((tmp_path / "features.json").read_text())["road"]
    opts = render.Options(
        out=tmp_path / "test.mp4", size=(800, 450), aspect="16:9", cam="chase", fps=6, start=2, end=17
    )
    key = render._fingerprint(tmp_path, opts)
    tile.write_bytes(b"other")
    assert render._fingerprint(tmp_path, opts) != key


def test_profile_ignores_only_below_conservative_boundary(tmp_path):
    profile = tmp_path / "cfg.json"
    spec = {"imageSize": [6, 12], "stride": 3, "firstExcludedRow": [7, 10, 10]}
    profile.write_text(json.dumps({"rearExclusion": spec}))
    valid = np.array(hw4.rear_exclusion(profile, (6, 12)))
    assert (valid > 0).sum(axis=0).tolist() == [4, 5, 6, 7, 7, 7]
    with pytest.raises(ValueError, match="must match"):
        hw4.rear_exclusion(profile, (5, 12))


def test_bundle_uses_only_viewer_files_and_never_clobbers(tmp_path):
    src, dest = tmp_path / "viewer", tmp_path / "export"
    src.mkdir()
    for name in ["index.html", "scene.ply", "scene_raw.ply", "path.json", "raw.txt"]:
        (src / name).write_text("data")
    (src / "features.json").write_text(json.dumps({"model": True, "sounds": ["user.mp3"]}))
    bundle.build(src, dest, ("index.html",))
    assert (dest / "scene/scene.ply").is_file()
    assert not (dest / "scene/scene_raw.ply").exists()
    assert not (dest / "scene/raw.txt").exists()
    assert json.loads((dest / "scene/features.json").read_text()) == {"model": False, "sounds": [], "offline": True}
    compile((dest / "replay.py").read_text(), "replay.py", "exec")
    with pytest.raises(SystemExit, match="already exists"):
        bundle.build(src, dest, ("index.html",))


def test_tracking_separates_crossing_detections_and_survives_a_missing_frame():
    def hit(i, x, name):
        return actors.Hit(
            i,
            "front",
            {"class": name},
            np.array([x, 120.0]),
            np.array([35.0, 24.0]),
            np.array([x / 20, 0.0, 16.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([2.0, 1.8]),
            16.0,
        )

    batches = []
    for i in range(10):
        pair = [hit(i, 100 + i * 10, "car"), hit(i, 190 - i * 10, "truck")]
        if i == 3:
            pair.pop()
        batches.append(pair if i % 2 else pair[::-1])
    tracks = actors.link(batches, 1, 6)
    assert sorted(map(len, tracks)) == [9, 10]
    for track in tracks:
        assert len({h.obj["class"] for h in track}) == 1


def test_vehicle_duplicate_classes_do_not_split_a_lead_track():
    def obj(kind, score, x):
        return {"box": [x, 310, x + 65, 357], "class": kind, "score": score}

    sedan, other = obj("car", 0.9, 449), obj("truck", 0.62, 468)
    mixed = [obj("truck", 0.47, 448), sedan, other]
    assert list(actors.distinct_vehicles(mixed)) == [sedan, other]
    batches = []
    for i in range(10):
        # A temporary label change shifts the range prior but leaves pixel motion intact.
        height = 2 if i in (3, 5) else 1.5
        depth = height * 24
        hit = actors.Hit(
            i,
            "front",
            obj("truck" if height == 2 else "car", 0.8, 449),
            np.array([481, 333]),
            np.array([65, 47]),
            np.array([0, 0, depth + i * 4]),
            np.array([0, 0, 1]),
            np.array([height * 1.4, height]),
            depth,
        )
        batches.append([hit])
    assert [len(track) for track in actors.link(batches, 1, 6)] == [10]
    assert [len(track) for track in actors.link(batches, 1, 6, breaks={6})] == [6, 4]


def test_fixed_rig_rescales_only_pixel_parameters():
    fixed = {"front": {"size": [1152, 746], "params": [1440, 576, 373, -0.11, 0.03], "model": "RADIAL_FISHEYE"}}
    small = SimpleNamespace(width=960, height=622)
    rig.initialize_lens(small, "front", fixed)
    np.testing.assert_allclose(small.params, [1200, 480, 311, -0.11, 0.03])
    assert small.has_prior_focal_length
    with pytest.raises(SystemExit, match="aspect"):
        rig.initialize_lens(SimpleNamespace(width=960, height=512), "front", fixed)


def test_comparison_uses_rgb_and_equal_panel_sizes():
    pytest.importorskip("cv2")
    bgr = np.zeros((80, 120, 3), np.uint8)
    bgr[:, :, 2] = 255
    draw = compare.layout(36, 15)
    frame = draw(bgr, bgr, 0, 10)
    assert tuple(frame.shape[:2]) == compare.SIZE[::-1]
    np.testing.assert_array_equal(frame[500, 1000], [255, 0, 0])
    np.testing.assert_array_equal(frame[500, 2000], [255, 0, 0])


def test_comparison_marks_the_first_recorded_sample_after_a_gap():
    assert compare.timecode(59.999) == "1:00.00"
    assert compare.timecode(10655 / 36) == "4:55.97"
    assert compare.discontinuities([{"seq": x} for x in [9, 10, 12, 13, 30]]) == [(2, 1), (4, 16)]
    pytest.importorskip("cv2")
    sample = np.zeros((50, 90, 3), np.uint8)
    draw = compare.layout(36, 120, [(2160, 31)])
    a, b = [draw(sample, sample, t, 3) for t in (59.5, 60)]
    np.testing.assert_array_equal(a[995, 1170], [255, 193, 107])
    assert not np.array_equal(a[:100, 2100:], b[:100, 2100:])
