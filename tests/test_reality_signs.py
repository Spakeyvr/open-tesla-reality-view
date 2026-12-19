"""Static panel geometry, image provenance and false positive guards."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import signs


def scene(kind=True):
    size = (1280, 720)
    align = np.zeros(4)
    cam = signs.lenses(align)["front"]
    i = np.arange(24)
    distance = i * 1.1
    motion = SimpleNamespace(
        align=align,
        basis=np.tile(np.eye(3), (len(i), 1, 1)),
        pos=np.column_stack([0 * i, 0 * i, distance]),
        distance=distance,
    )
    panel = np.array([3.5, 2.7, -41, 1.30 if kind else 2.8, 1.30 if kind else 1.1, -0.17, 0.02])
    quads = signs._project(signs._quad(panel, kind), i, motion, cam, size)
    rows = np.column_stack([i, np.full(len(i), int(not kind)), np.full(len(i), int(kind)), quads.reshape(len(i), 8)])
    front = SimpleNamespace(fps=10, pts=i / 10, size=size, digest="fixture")
    clip = SimpleNamespace(first=0, streams={"front": front})
    rec = SimpleNamespace(clips=[clip], cut=i == 0, groups=lambda: [(0, len(i))])
    return rec, motion, cam, size, panel, rows


@pytest.mark.parametrize("diamond", [True, False])
def test_multiview_geometry_and_parallax(diamond):
    _, motion, cam, size, panel, rows = scene(diamond)
    rows[3, 3:] += 40  # mismatched detection
    p, err, accepted = next(signs._solve(rows, motion, cam, size, 10))
    assert 3 not in accepted[:, 0]
    assert np.max(err) < 0.05
    np.testing.assert_allclose(p[:5], panel[:5], atol=0.01)
    assert abs(p[5] - panel[5]) < 0.025
    motion.distance[:] = 0
    assert not list(signs._solve(rows, motion, cam, size, 10))


def test_keep_background_outside_sign_volume():
    panel = dict(center=[1, 3, 7], normal=[1, 0, 0], up=[0, 1, 0], kind="diamond", width=1.2, height=1.2)
    xyz = np.array([[1, 3, 7], [1, 3.55, 7], [1, 3.6, 7.6], [3, 3, 7], [4, 3, 7], [1, 0, 7], [1, 3, 12]], float)
    assert signs.mask(xyz, [panel]).tolist() == [False, False, True, False, True, True, True]
    panel["kind"] = "rectangle"
    assert not signs.mask(xyz, [panel])[2]
    assert signs.mask(xyz, []).all()


def test_color_and_silhouette_proposals():
    cv2 = pytest.importorskip("cv2")
    image = np.full((640, 960, 3), 75, np.uint8)
    q = np.array([[300, 100], [360, 160], [300, 220], [240, 160]], np.int32)
    cv2.fillConvexPoly(image, q, (10, 190, 224))
    cv2.rectangle(image, (520, 200), (630, 250), (80, 140, 4), -1)
    rows = signs._detect(image)
    assert [0, 1] in rows[:, :2].tolist()
    assert [1, 0] in rows[:, :2].tolist()
    assert signs._wide_panel(image, q) == (False, None)
    # A patch of a wide brown sign can look like a diamond at low resolution.
    cv2.rectangle(image, (70, 108), (370, 212), (47, 85, 110), -1)
    wide, rectangle = signs._wide_panel(image, q)
    assert wide
    np.testing.assert_allclose(np.ptp(rectangle, axis=0), [300, 104], atol=6)


@pytest.mark.parametrize("intensity", [155, 232])
def test_pale_panel_keeps_ink_and_rejects_empty_or_inclined_shapes(intensity):
    cv2 = pytest.importorskip("cv2")
    image = np.full((480, 860, 3), 68, np.uint8)
    pale = (intensity,) * 3
    dark = (35, 38, 40)
    cv2.rectangle(image, (95, 74), (155, 150), pale, -1)
    cv2.rectangle(image, (124, 149), (125, 300), pale, -1)  # thin support
    cv2.putText(image, "30", (100, 133), cv2.FONT_HERSHEY_SIMPLEX, 1.24, dark, 4)
    cv2.rectangle(image, (260, 74), (320, 150), pale, -1)  # empty wall
    cv2.rectangle(image, (701, 52), (708, 280), pale, -1)  # pole
    corners = cv2.boxPoints(((510, 130), (62, 84), 32)).astype(np.int32)
    cv2.fillConvexPoly(image, corners, pale)
    cv2.circle(image, (510, 130), 15, dark, -1)
    rows = signs._detect(image)
    (proposal,) = rows[rows[:, 0] == signs.WHITE]
    np.testing.assert_allclose(proposal[2:].reshape(4, 2).mean(axis=0), [125, 112], atol=3)
    assert signs._printed_face(image[74:151, 95:156])
    assert not signs._printed_face(image[74:151, 260:321])
    # A gap between buildings with a small patch of dark background
    # may have high overall contrast and apparently stable corners.
    gap = np.full((94, 88, 3), pale, np.uint8)
    gap[:14] = gap[:, :14] = gap[:, -13:] = dark
    gap[30:44, 37:70] = dark
    assert not signs._printed_face(gap)


def test_build_keeps_observed_markings_and_alpha(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    rec, motion, _, size, expected, rows = scene()

    def exposures(front, requests, offset, cancel=None):
        for i in sorted(requests):
            image = np.full((*size[::-1], 3), 70, np.uint8)
            q = rows[i, 3:].reshape(-1, 2).round().astype(np.int32)
            x, y = q.mean(axis=0).astype(int)
            radius = round(np.ptp(q[:, 0]) * 0.13)
            cv2.fillConvexPoly(image, q, (14, 186, 231))
            cv2.circle(image, (x, y), radius, (21, 23, 20), -1)
            yield i, image

    monkeypatch.setattr(signs, "_scan", lambda *_: rows.copy())
    monkeypatch.setattr(signs, "_exposures", exposures)
    folder = tmp_path / "world"
    panels = signs.build(folder, rec, motion, [], range(len(rows)), tmp_path)
    assert len(panels) == 1
    panel = json.loads(json.dumps(panels, allow_nan=False))[0]
    assert panel["kind"] == "diamond"
    assert panel["post"] is None
    assert panel["normal"][2] > 0.9
    np.testing.assert_allclose(panel["center"], expected[:3], atol=0.15)
    data = cv2.imread(str(folder / panel["texture"]), cv2.IMREAD_UNCHANGED)
    h, w, _ = data.shape
    assert data[0, 0, 3] == 0
    assert data[h // 2, w // 2, 3] == 255
    assert data[h // 2, w // 2, :3].max() < 30
    assert data[h // 2, w // 4, 2] > 215
    # Fresh output directories reuse completed measurements and PNG bytes.
    monkeypatch.setattr(signs, "_exposures", lambda *_: pytest.fail("unexpected real decode"))
    again = signs.build(tmp_path / "repeat", rec, motion, [], range(len(rows)), tmp_path)
    assert again == panels
    assert (tmp_path / "repeat" / panel["texture"]).read_bytes() == (folder / panel["texture"]).read_bytes()
    blockers = [
        SimpleNamespace(camera="front", box=np.array([0, 0, *size]), shape=size, index=i) for i in range(len(rows))
    ]
    assert not signs.build(folder, rec, motion, blockers, range(len(rows)), tmp_path)
    # A sequence broken into short unrelated shots cannot supply parallax.
    rec.cut[::4] = True
    assert not signs.build(folder, rec, motion, [], range(len(rows)), tmp_path)


def test_reject_inconsistent_markings():
    pytest.importorskip("cv2")
    rec, motion, cam, size, p, rows = scene()
    rng = np.random.default_rng(42)
    group = [
        signs._Exposure(row, 55, rng.integers(0, 255, (100, 100, 4), dtype=np.uint8), 1, 0.8, 20, 1) for row in rows
    ]
    for e in group:
        e.texture[:, :, 3] = 255
    assert signs._panel(group, p[:3], motion, cam, size, next(iter(rec.groups()))) is None


def test_interrupted_scan_restores_threads(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    rec, motion, *_ = scene()
    before = cv2.getNumThreads()

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(signs, "_scan", stop)
    with pytest.raises(KeyboardInterrupt):
        signs.build(tmp_path / "result", rec, motion, [], range(20), tmp_path)
    assert cv2.getNumThreads() == before
    assert not list((tmp_path / "signs").iterdir())


def test_post_cleanup_preserves_terrain_nearby_trees_and_unmeasured_posts():
    panel = dict(center=[0, 3, 0], normal=[1, 0, 0], up=[0, 1, 0], width=1.2, height=1.2, kind="diamond")
    xyz = np.array(
        [
            [0, 0, 0],  # road
            [0, 0.03, 0.20],  # surface uncertainty
            [0, 0.1, 0.20],  # leaning base
            [0.50, 1.4, 0.15],  # depth error
            [0, 1.8, 0],  # old pole
            [0.05, 0.3, 0.38],  # vegetation alongside
            [1.35, 1.2, 0],  # beyond narrow depth corridor
            [0, -0.1, 0.10],
        ]
    )
    assert signs.mask(xyz, [panel]).all()
    panel["post"] = [0, 0, 0]
    assert signs.mask(xyz, [panel]).tolist() == [True, True, False, False, False, True, True, True]


def test_complete_multicolor_panel_beats_individual_fields_and_retains_neighbor():
    face = dict(center=[0, 3, -10], normal=[0, 0, 1], up=[0, 1, 0], width=2.2, height=1.0)
    left = dict(face, center=[-0.55, 3, -10], width=1.1)
    right = dict(face, center=[0.55, 3, -10.05], width=1.1)
    lower = dict(face, center=[0, 2.1, -10.02], height=0.8)
    duplicate = dict(face, center=[0, 3, -10.1], width=2.3)
    results = [(3, left, b"l"), (3, right, b"r"), (2, face, b"f"), (1, duplicate, b"d"), (1, lower, b"b")]
    assert list(signs._unique(results)) == [(face, b"f"), (lower, b"b")]


def test_mp4_scan_recovers_stationary_panel_and_support(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rec, motion, _, size, expected, rows = scene()
    front = rec.clips[0].streams["front"]
    front.path = tmp_path / "front.mp4"
    writer = cv2.VideoWriter(str(front.path), cv2.VideoWriter_fourcc(*"mp4v"), front.fps, size)
    if not writer.isOpened():
        pytest.skip("OpenCV has no MPEG-4 encoder")
    try:
        for row in rows:
            image = np.full((*size[::-1], 3), 95, np.uint8)
            q = row[3:].reshape(-1, 2).round().astype(np.int32)
            x, y = q.mean(axis=0).astype(int)
            radius = round(np.ptp(q[:, 0]) * 0.13)
            half = round(np.ptp(q[:, 0]) * 0.035)
            cv2.rectangle(image, (x - half, y), (x + half, len(image) - 1), (25, 25, 25), -1)
            cv2.fillConvexPoly(image, q, (14, 186, 231))
            cv2.circle(image, (x, y), radius, (21, 23, 20), -1)
            writer.write(image)
    finally:
        writer.release()
    result = signs.build(tmp_path / "out", rec, motion, [], range(len(rows)), tmp_path)
    assert len(result) == 1
    assert result[0]["kind"] == "diamond"
    np.testing.assert_allclose(result[0]["center"], expected[:3], atol=0.2)
    np.testing.assert_allclose(result[0]["post"], [expected[0], 0, expected[2]], atol=0.2)


def test_split_views_reject_inconsistent_depth():
    _, motion, cam, size, panel, rows = scene()
    assert signs._consistent(rows, motion, cam, size, panel[:3])
    other = panel.copy()
    other[2] -= 1.5
    i = rows[::2, 0].astype(int)
    rows[::2, 3:] = signs._project(signs._quad(other, True), i, motion, cam, size).reshape(-1, 8)
    assert not signs._consistent(rows, motion, cam, size, panel[:3])


def test_adjacent_panels_need_matching_print_and_geometry(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from tsplat.reality.recording import Reader

    rec, motion, cam, size, _, _ = scene(False)
    src = rec.clips[0].streams["front"]
    rec.locate = lambda frame, camera: (src, frame)
    upper = dict(kind="rectangle", center=[2, 2.6, -33], width=2, height=0.8, up=[0, 1, 0], normal=[0, 0, 1], frame=21)
    lower = dict(upper, center=[2, 1.4, -33], frame=22, post=[2, 0, -33])
    assert signs._contiguous(upper, lower)
    for wrong in (
        dict(lower, center=[2, 1.4, -32]),  # separate structure
        dict(lower, center=[2.5, 1.4, -33]),
        dict(lower, kind="diamond"),
        dict(lower, width=1.5),
        dict(lower, normal=[0.6, 0, 0.8]),
        dict(lower, center=[2, 0.8, -33]),
    ):
        assert not signs._contiguous(upper, wrong)

    pixels = np.full((125, 125, 3), (30, 45, 114), np.uint8)
    pixels[50:75] = 210
    pixels[10:30, 20:70] = 155
    pixels[82:116, 60:111] = 165
    vertices = signs._quad(np.array([2, 2, -33, 2, 2, 0, 0]), 0)

    def decode(self, stream, i):
        assert stream is src
        q = signs._project(vertices, np.array([i]), motion, cam, size)[0]
        uv = (signs._vertices(0) * [1, -1] + 0.5) * 124
        warp = cv2.getPerspectiveTransform(uv.astype("f"), q.astype("f"))
        return cv2.warpPerspective(pixels, warp, size)

    monkeypatch.setattr(Reader, "frame", decode)
    panels = [(upper, cv2.imencode(".png", pixels[:50])[1]), (lower, cv2.imencode(".png", pixels[-50:])[1])]
    ((joined, texture),) = signs._complete_faces(panels, rec, motion, cam)
    np.testing.assert_allclose(joined["center"], [2, 2, -33])
    assert joined["height"] == 2 and joined["post"] == lower["post"]
    print_ = cv2.imdecode(texture, cv2.IMREAD_COLOR)
    assert print_[len(print_) // 2].mean() > 200
    # When one band is occluded or the gap isn't part of a bright stripe
    # leave both independent measurements untouched.
    pixels[50:75] = 10
    assert len(list(signs._complete_faces(panels, rec, motion, cam))) == 2
    pixels[50:75] = 210
    pixels[75:] = 50
    assert len(list(signs._complete_faces(panels, rec, motion, cam))) == 2
    rec.locate = lambda frame, camera: (None, -1)
    assert len(list(signs._complete_faces(panels, rec, motion, cam))) == 2


def test_integral_correlation_matches_all_diamond_templates():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(42)
    radii = (5, 7, 10, 14, 20, 28, 40)
    for small in (rng.integers(0, 256, (107, 167), dtype=np.uint8), np.full((107, 167), 255, np.uint8)):
        for radius, response in signs._correlation(small, radii):
            pad = radius + 2
            y, x = np.mgrid[-pad : pad + 1, -pad : pad + 1]
            template = ((abs(x) + abs(y)) <= radius).astype(np.uint8) * 255
            expected = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
            np.testing.assert_allclose(response, expected, atol=5e-6)


def test_parallel_cancel_joins_active_decoders(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError
    from threading import Barrier, Event

    rec, motion, *_ = scene()
    rec.clips *= 3
    cancel = Event()
    enter = Barrier(2, timeout=4)
    left = []

    def measure(clip, motion, cam, cache, boxes, cuts, stopped):
        try:
            enter.wait()
            cancel.set()
            signs._checkpoint(stopped)
        finally:
            left.append(clip)

    monkeypatch.setattr(signs, "_cached", measure)
    with pytest.raises(CancelledError):
        signs.build(tmp_path / "out", rec, motion, [], range(20), tmp_path, workers=2, cancel=cancel)
    assert len(left) == 2
    assert not list((tmp_path / "out").iterdir())
    with pytest.raises(CancelledError):
        signs.build(tmp_path / "unused", rec, motion, [], range(20), tmp_path, cancel=cancel)
    assert not (tmp_path / "unused").exists()


def test_tied_diamonds_keep_reference_order(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    y, x = np.mgrid[:170, :600]
    mask = (((abs(x - 130) + abs(y - 85)) <= 14) | ((abs(x - 410) + abs(y - 85)) <= 14)).astype(np.uint8) * 255
    found = list(signs._diamonds(mask))

    def reference(small, radii):
        for r in radii:
            pad = r + 2
            y, x = np.mgrid[-pad : pad + 1, -pad : pad + 1]
            template = ((abs(x) + abs(y)) <= r).astype(np.uint8) * 255
            yield r, cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)

    monkeypatch.setattr(signs, "_correlation", reference)
    assert len(found) == 2
    np.testing.assert_array_equal(found, list(signs._diamonds(mask)))


def test_sequential_clip_cancel_during_long_gap(monkeypatch):
    pytest.importorskip("cv2")
    from concurrent.futures import CancelledError
    from threading import Event

    from tsplat.reality.recording import Reader

    cancel = Event()
    pts = np.arange(1000) / 36
    pts[500:] += 0.2
    front = SimpleNamespace(fps=36, pts=pts)

    def frame(self, stream, index):
        assert stream is front and index < 100
        self.i = index
        cancel.set()

    monkeypatch.setattr(Reader, "frame", frame)
    with pytest.raises(CancelledError):
        list(signs._exposures(front, [900], 0, cancel.is_set))
