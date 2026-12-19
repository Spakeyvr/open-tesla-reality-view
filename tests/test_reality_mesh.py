"""Small synthetic scenes: projection, sampling and occlusion need no drive or detector."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import raster, texture
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import Chase, lenses, yaw
from tsplat.reality.shape import PRIOR
from tsplat.reality.surface import Traffic, _roll
from tsplat.reality.surface_mesh import build
from tsplat.reality.tracking import Track

native = pytest.mark.skipif(not shutil.which("c++"), reason="requires C++17")


@pytest.mark.parametrize("kind", range(len(PRIOR)))
def test_shell_and_axles(kind):
    size = PRIOR[kind]
    mesh = build(kind, size, 192)
    assert np.isfinite(mesh.xyz).all() and np.isfinite(mesh.normal).all()
    assert np.all(mesh.uv >= 0) and np.all(mesh.uv < mesh.atlas_size)
    assert mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.xyz)
    assert 0 < mesh.body_faces < len(mesh.faces)
    assert np.max(mesh.xyz[:, 1]) == pytest.approx(size[1], abs=0.03)
    # Wheel contacts exist at the corners, not on the bumper or on a flat billboard.
    for axle in mesh.axles:
        for sign in (-1, 1):
            tire = (abs(mesh.xyz[:, 2] - axle) < 0.05) & (mesh.xyz[:, 0] * sign > size[0] * 0.35)
            assert np.min(mesh.xyz[tire, 1]) == pytest.approx(0, abs=0.01)


@native
def test_projection_and_depth_order():
    # A vertex on the far edge contributes less than in affine screen space.
    tri = np.int32([[0, 1, 2]])
    xyz = np.float32([[0, 0, 1], [8, 0, 2], [0, 8, 2]])
    attrs = np.float32([[0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 1, 0]])
    colors = np.zeros((2, 2, 3), np.uint8)
    colors[:, 1] = 240
    frame = np.zeros((9, 9, 3), np.uint8)
    out = np.full((9, 9), np.inf, np.float32)
    raster.draw(xyz, tri, attrs, colors, out, frame)
    assert out[2, 2] == pytest.approx(4 / 3)
    assert frame[2, 2, 1] == 40
    before = frame.copy()
    xyz[:, 2] += 2
    raster.draw(xyz, tri, attrs, 255 - colors, out, frame)
    np.testing.assert_array_equal(frame, before)
    with pytest.raises(ValueError, match="triangle indices"):
        raster.depth((9, 9), xyz, np.int32([[0, 1, -1]]))
    with pytest.raises(ValueError, match="contiguous"):
        raster.depth((9, 9), xyz[:, ::-1], tri)


def _track(kind=1):
    return Track(
        72,
        kind,
        PRIOR[kind],
        0,
        np.array([[-3.0, 0.0, 1.0], [-3.0, 0.0, 3.0], [-3.0, 0.0, 5.0]]),
        np.zeros(3),
        np.array([1.0, 1.0, 0.0]),
        [],
    )


@native
def test_fixed_texture_ego_depth_and_endpoint(tmp_path):
    pytest.importorskip("cv2")
    track = _track()
    chase = Chase(640, 360)
    motion = SimpleNamespace(align=[0.0, 0.0, 0.0, 0.0], angle=np.zeros(3), to_world=lambda p, i: p)
    traffic = Traffic(None, motion, [track], chase, tmp_path)
    blank = np.full((360, 640, 3), 97, np.uint8)
    first = blank.copy()
    traffic.render(first, 0)
    assert np.count_nonzero(first != blank) > 900
    hidden = blank.copy()
    blocker = np.full(blank.shape[:2], 0.1, np.float32)
    traffic.render(hidden, 0, blocker)
    np.testing.assert_array_equal(hidden, blank)
    assert np.all(blocker == np.float32(0.1))
    other = blank.copy()
    traffic.render(other, 1)
    assert not np.array_equal(first, other)
    faded = blank.copy()
    traffic.render(faded, 2)
    np.testing.assert_array_equal(faded, blank)
    repeat = blank.copy()
    traffic.render(repeat, 0)
    np.testing.assert_array_equal(first, repeat)
    assert len(list((tmp_path / "traffic").glob("*.png"))) == 1
    traffic.close()


def _exposure(mesh, centre, angle, paint):
    cv2 = pytest.importorskip("cv2")
    size = (480, 320)
    lens = lenses([0, 0, 0, 0])["front"]
    xyz = centre + yaw(mesh.xyz, angle)
    uv = lens.project(xyz, size)
    projected = np.column_stack([uv, np.linalg.norm(xyz - lens.centre, axis=1)]).astype(np.float32)
    surface = raster.depth(size, projected, mesh.faces)
    mask = np.isfinite(surface).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(mask)
    png = cv2.imencode(".png", mask[y : y + h, x : x + w])[1].tobytes()
    obs = Observation(0, "front", 2, 0.95, np.array([x, y, x + w, y + h]), size, np.tile(paint, (3, 1)), png)
    view = texture.Exposure(obs, lens, centre, angle, 170, np.pi - angle)
    frame = np.full((size[1], size[0], 3), 240, np.uint8)
    frame[mask > 0] = paint
    view.load(frame)
    return view


@native
def test_color_reprojected_to_distinct_end_caps(tmp_path):
    cv2 = pytest.importorskip("cv2")
    track = _track()
    mesh = build(track.kind, track.size, 192)
    centre = np.array([0.0, 0.0, 12.0])
    rear = _exposure(mesh, centre, 0, [174, 65, 21])
    front = _exposure(mesh, centre, np.pi, [16, 75, 169])
    path = tmp_path / "uv.png"
    texture.bake(track, [front, rear], 192, path)
    atlas = cv2.imread(str(path))
    for name, color in (("rear", [174, 65, 21]), ("front", [16, 75, 169])):
        x, y, w, h = mesh.charts[name]
        np.testing.assert_allclose(atlas[y + int(h * 0.70), x + w // 2], color, atol=2)


@native
def test_corrected_mask_translation():
    cv2 = pytest.importorskip("cv2")
    mask = np.zeros((120, 180), np.uint8)
    mask[40:91, 45:136] = 255
    pred = np.where(mask, np.float32(6), np.float32(np.inf))
    mask_png = cv2.imencode(".png", mask[40:91, 45:136])[1].tobytes()
    obs = Observation(7, "front", 2, 0.92, np.array([60.0, 34.0, 151.0, 85.0]), (180, 120), np.zeros((3, 3)), mask_png)
    view = SimpleNamespace(obs=obs, azimuth=0.0)
    u, slope, offset = texture.correspondence(view, pred)
    assert u[45] == pytest.approx(0)
    assert u[135] == pytest.approx(90)
    assert slope[90] * 65 + offset[90] == pytest.approx(25)


def test_motion_relative_to_ground_drives_tire_phase():
    track = _track()
    ego = np.array([[0, 0, 0], [0, 0, -2], [0, 0, -5]])
    motion = SimpleNamespace(angle=np.zeros(3), to_world=lambda p, i: p + ego[i])
    np.testing.assert_allclose(_roll(track, motion, 0.5), [0, 0, -2])


@native
def test_prepare_decodes_in_order_reuses_cache_and_invalidates_pose(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    track = _track()
    track.centres[:] = [0, 0, 12]
    track.angles[:] = [0, np.pi, 0]
    mesh = build(track.kind, track.size, 112)
    rear = _exposure(mesh, track.centres[0], 0, [180, 90, 10])
    front = _exposure(mesh, track.centres[0], np.pi, [10, 90, 180])
    front.obs.index = 1
    track.observations = [front.obs, rear.obs]
    reads = []
    stream = SimpleNamespace(path="demo.mp4", digest="demo")
    rec = SimpleNamespace(locate=lambda i, camera: (stream, i))
    rig = {"front": front.lens}

    def decode(self, stream, index):
        reads.append(index)
        frame = np.empty((320, 480, 3), np.uint8)
        frame[:] = track.observations[1 - index].color[1]
        return frame

    monkeypatch.setattr(texture.Reader, "frame", decode)
    original = texture.prepare(rec, [track], rig, tmp_path)
    assert reads == [0, 1]
    assert texture.prepare(rec, [track], rig, tmp_path) == original
    assert reads == [0, 1]
    track.centres[0, 0] += 0.04
    assert texture.prepare(rec, [track], rig, tmp_path) != original
    assert reads == [0, 1, 0, 1]


@native
def test_staggered_samples_follow_subpixel_edges():
    coords = np.float32([[0, -2, 1], [4, -2, 1], [0, 5, 1]])
    faces = np.int32([[0, 1, 2]])
    attrs = np.zeros((3, 4), np.float32)
    attrs[:, 2] = 1
    atlas = np.full((2, 2, 3), 127, np.uint8)
    z = np.full((2, 2), np.inf, np.float32)
    frame = np.zeros((2, 2, 3), np.uint8)
    raster.draw(coords, faces, attrs, atlas, z, frame, 1, True)
    np.testing.assert_array_equal(frame[:, 0, 0], [0, 127])
    np.testing.assert_array_equal(frame[:, 1, 0], [127, 127])


@native
def test_depth_of_all_vehicle_classes_in_oblique_views():
    chase = Chase(640, 360)
    for kind, size in enumerate(PRIOR):
        mesh = build(kind, size, 112)
        for angle in (-2.4, -0.35, 1.32):
            uvz = chase.project(yaw(mesh.xyz, angle), depth=True).astype(np.float32)
            expected = raster.depth((640, 360), uvz, mesh.faces)
            z = np.full_like(expected, np.inf)
            dst = np.zeros((360, 640, 3), np.uint8)
            attrs = np.column_stack((mesh.uv, np.ones((len(mesh.uv), 2), np.float32)))
            atlas = np.full((*mesh.atlas_size[::-1], 3), 112, np.uint8)
            raster.draw(uvz, mesh.faces, attrs, atlas, z, dst, mesh.body_faces)
            # Back-face culling must never open visible holes in a closed body.
            assert np.count_nonzero(expected + 0.02 < z) <= 2


def test_box_body_has_raised_capping_mirrors_and_paired_rear_contacts():
    width, height, length = size = PRIOR[3]
    mesh = build(3, size, 320)
    x, y, z = mesh.xyz.T
    for side in (-1, 1):
        rail = (x * side > width * 0.46) & (y > height + 0.005)
        assert np.ptp(z[rail]) > 0.68 * length
        assert np.max(mesh.normal[rail, 1]) > 0.90
        mirror = (x * side > width * 0.50 + 0.05) & (z > length * 0.24)
        assert np.ptp(y[mirror]) > 0.30
        assert np.min(y[mirror]) > 0.40 * height
        contact = (abs(z - mesh.axles[0]) < 0.10) & (y < 0.014) & (x * side > 0)
        assert np.ptp(x[contact]) > 0.13 * width
    # Neither a mirror nor the roof should lift the floor or extend the
    # box beyond the fitted bumper envelope.
    assert y.min() >= -0.001
    assert np.ptp(z) < length + 0.08


def test_wall_selection_values_panel_coverage_over_whole_mask_area():
    lens = lenses()["front"]
    shape = (1024, 663)
    centre = np.array([-4.4, 0.0, 17.0])

    def view(box):
        obs = Observation(0, "front", 7, 0.9, np.array(box), shape, np.zeros((3, 3)), b"")
        return texture.Exposure(obs, lens, centre, 0.0, 100.0, 2.8)

    panel = view([0, 40, 640, 620])
    corner = view([0, 40, 220, 620])
    candidates = texture._wall_exposures([corner, panel], PRIOR[3])
    assert len(candidates) == 1 and candidates[0] is panel
    assert not texture._wall_exposures([corner], PRIOR[3])


def test_box_material_cache_is_separate_from_previous_atlas(tmp_path):
    import hashlib

    for kind in (0, 3):
        track = _track(kind)
        previous = hashlib.sha256(f"traffic-v5/{kind}/192".encode())
        previous.update(np.float32(track.size).tobytes())
        path = texture.texture_path(tmp_path, track, [], 192)
        assert (path.stem == previous.hexdigest()) == (kind != 3)


def test_pickup_has_a_recessed_floor_and_raised_bed_rails():
    width, height, length = size = PRIOR[2]
    mesh = build(2, size, 320)
    x, y, z = (mesh.xyz / [width / 2, height, length]).T
    bed = (z > -0.44) & (z < -0.19)
    for side in (-1, 1):
        rail = bed & (x * side > 0.86)
        assert np.max(y[rail]) > 0.63
    assert 0.43 < y[bed & (abs(x) < 0.6)].max() < 0.48
    cab = (z > -0.075) & (z < 0.09) & (y > 0.97) & (abs(x) < 0.52)
    assert y[cab].max() > 0.995
    assert np.ptp(y[cab]) > 0.004
    assert np.max(np.abs(z)) <= 0.501


@native
def test_unobserved_pickup_cab_uses_measured_paint_and_separate_window(tmp_path):
    cv2 = pytest.importorskip("cv2")
    track = _track(2)
    mesh = build(2, track.size, 512)
    path = tmp_path / "truck.png"
    texture.bake(track, [], 512, path)
    atlas = cv2.imread(str(path))
    x, y, w, h = mesh.charts["top"]
    section = atlas[y : y + h, x : x + w].mean(axis=-1)
    # Locate the centre of the back glass by its physical height on the cab.
    q = np.argmin(np.linalg.norm(mesh.xyz / track.size - [0, 0.80, -0.14], axis=1))
    u, v = np.rint(mesh.uv[q]).astype(int) - [x, y]
    assert 0 <= u < w and 0 <= v < h
    assert section[v, u] < section[v, u + w // 7] * 0.67
    assert np.ptp(section[:, u]) > 40
    assert section[v, u - w // 6] < section[v, u + w // 7] * 0.55
    assert texture.texture_path(tmp_path, track, [], 512) != texture.texture_path(tmp_path, _track(1), [], 512)


def test_contour_crop_retains_sensor_coordinates():
    from scipy.ndimage import gaussian_filter1d

    mask = np.zeros((152, 270), bool)
    mask[57:110, 82:133] = True
    mask[94:117, 129:146] = True
    mask[:, 90:93] = False
    mask[0, 149] = True
    lo, hi = texture._bounds(mask)
    np.testing.assert_array_equal(lo, [82, 0])
    np.testing.assert_array_equal(hi, [149, 116])
    x = np.arange(mask.shape[1])
    keep = mask.any(axis=0)
    full = mask.argmax(axis=0), len(mask) - 1 - mask[::-1].argmax(axis=0)
    for result, values in zip(texture._column_extents(mask, lo, hi), full, strict=True):
        expected = gaussian_filter1d(np.interp(x, x[keep], values[keep]), max(0.7, keep.sum() * 0.019))
        np.testing.assert_array_equal(result, expected)


def test_separate_decoders_share_one_ordered_bake(monkeypatch, tmp_path):
    from threading import Barrier, get_ident

    track = _track()
    start = Barrier(2, timeout=5)
    calls = {}
    closed = []
    consumer = get_ident()

    class FakeReader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(self)

        def frame(self, stream, i):
            if self not in calls:
                calls[self] = []
                start.wait()
            calls[self].append((stream.path, i))
            return i

    class View:
        def load(self, frame, *, ambient):
            self.image = (frame, ambient)

    views = [View() for _ in range(3)]
    files = [SimpleNamespace(path=p) for p in ("a.mp4", "b.mp4")]
    todo = [
        (files[s], i, view, track, k == 0)
        for k, (view, (s, i)) in enumerate(zip(views, [(0, 8), (1, 3), (0, 2)], strict=True))
    ]
    baked = []

    def bake(t, photos, res, path):
        assert get_ident() == consumer
        baked.append((t.uid, [v.image for v in photos], res, path))

    monkeypatch.setattr(texture, "Reader", FakeReader)
    monkeypatch.setattr(texture, "bake", bake)
    texture._prepare_atlases(todo, {track.uid: [3, views]}, {track.uid: (tmp_path, 112)})
    assert sorted(calls.values()) == [[("a.mp4", 2), ("a.mp4", 8)], [("b.mp4", 3)]]
    assert set(closed) == set(calls)
    assert baked == [(track.uid, [(8, True), (3, False), (2, False)], 112, tmp_path)]
    assert all(v.image is None for v in views)


@pytest.mark.parametrize("interrupt", [False, True])
def test_decode_or_bake_failure_closes_producers(monkeypatch, tmp_path, interrupt):
    stream = SimpleNamespace(path="a.mp4")
    closed = []

    def read(self, stream, i):
        if not interrupt:
            raise OSError("decoding failed")
        return i

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(texture.Reader, "frame", read)
    monkeypatch.setattr(texture.Reader, "close", lambda self: closed.append(self))
    monkeypatch.setattr(texture, "bake", stop)
    todo, pending, paths = [], {}, {}
    for uid in range(48):
        view = SimpleNamespace(load=lambda frame, ambient: None)
        todo.append((stream, uid, view, SimpleNamespace(uid=uid), True))
        pending[uid] = [1, [view]]
        paths[uid] = (tmp_path, 112)
    with pytest.raises(KeyboardInterrupt if interrupt else OSError):
        texture._prepare_atlases(todo, pending, paths)
    assert len(closed) == 1
