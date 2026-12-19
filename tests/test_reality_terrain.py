"""Fixed terrain geometry and atlas, including source gaps and occlusions."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import terrain
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import flat, lenses
from tsplat.reality.motion import Motion
from tsplat.reality.recording import Recording

pytest.importorskip("cv2")


def drive(count, step=1.0, cuts=()):
    i = np.arange(count)
    cut = np.isin(i, [0, *cuts])
    rec = Recording([], Fraction(36), i / 36, cut, [{}] * count, np.cumsum(cut) - 1)
    motion = Motion(flat(0, i * step), i * 0.0, np.full(count, step * 36), i * abs(step), np.zeros(4), {})
    return rec, motion


def front_only(rec, monkeypatch, image):
    stream = SimpleNamespace(size=(320, 204))
    rec.locate = lambda i, camera: (stream, i) if camera == "front" else (None, -1)

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def frame(self, stream, i):
            return image(i)

    monkeypatch.setattr(terrain, "Reader", Reader)


def test_adjacent_sections_share_exact_edges_and_texture_lattice(monkeypatch, tmp_path):
    rec, motion = drive(44, 0.87)
    motion.pos[:, 1] = motion.distance * 0.017
    motion.angle = motion.distance * 0.004
    checked = []

    def texture(tile, *_):
        checked.append(tile)
        return np.zeros((tile.size[1], tile.size[0], 3), np.uint8)

    monkeypatch.setattr(terrain, "_texture", texture)
    a, b, c = 12, 21, 33
    (left,) = terrain.build(rec, motion, [], a, b, tmp_path)
    (right,) = terrain.build(rec, motion, [], b, c, tmp_path)
    for xyz, faces, uv, image in [left, right]:
        assert xyz.dtype == uv.dtype == np.float32
        assert faces.dtype == np.int32 and faces.max() < len(xyz)
        assert np.isfinite(uv).all() and uv.min() > 0 and uv.max() < 1
        assert image.dtype == np.uint8 and max(image.shape) <= 4096
        p, q, r = xyz[faces].transpose(1, 0, 2)
        assert np.all(np.cross(q - p, r - p)[:, 1] > 0)
    width = np.count_nonzero(left[2][:, 1] == left[2][-1, 1])
    np.testing.assert_array_equal(left[0][-width:], right[0][:width])
    np.testing.assert_array_equal(right[0][width // 2], motion.pos[b].astype("f"))
    assert np.linalg.norm(right[0][0] - motion.pos[b]) >= 22
    # In WebGL a texel centre sits at (u*width-.5, v*height-.5).
    y = [uv[:, 1] * img.shape[0] - 0.5 for _, _, uv, img in (left, right)]
    np.testing.assert_allclose((y[0][-1] - y[1][0]) % 1, 0, atol=0.0002)
    assert y[1][0] > 4 and y[0][-1] < left[3].shape[0] - 4


def test_projection_applies_camera_attitude_and_elevation():
    _, motion = drive(3)
    motion.pos[1] = [41, 7, -90]
    a = 0.17
    c, s = np.cos(a), np.sin(a)
    basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    motion.basis = np.broadcast_to(basis, (3, 3, 3))
    lens = lenses(motion.align)["front"]
    local = flat(np.array([[-1, 0.4]]), 10)
    world = local @ basis.T + motion.pos[1]
    uv, weight = terrain._projection(world, motion, 1, "front", lens, (800, 512))
    np.testing.assert_allclose(uv * [800, 512], lens.project(local, (800, 512)), atol=0.0001)
    assert weight.min() > 0


def test_hidden_traffic_and_hood_are_not_baked(monkeypatch, tmp_path):
    rec, motion = drive(50)

    def frame(i):
        image = np.full((204, 320, 3), [108, 120, 105], np.uint8)
        image[120:153, 144:173] = [0, 0, 245]
        image[182:] = [0, 0, 255]
        return image

    front_only(rec, monkeypatch, frame)
    obs = [
        Observation(i, "front", 2, 1, np.array([144, 120, 173, 153]), (320, 204), np.zeros(3), b"")
        for i in range(0, 50, 3)
    ]
    *_, atlas = next(terrain.build(rec, motion, obs, 23, 31, tmp_path))
    assert atlas[..., 2].max() <= 106
    assert atlas[..., 1].min() >= 118


@pytest.mark.parametrize("step", [1.0, -1.0, 0.0])
def test_unobserved_margins_and_cuts(monkeypatch, tmp_path, step):
    rec, motion = drive(10, step, cuts=(5,))
    monkeypatch.setattr(terrain, "_PPM", 16)
    front_only(rec, monkeypatch, lambda i: np.full((204, 320, 3), 70 if i < 5 else 160, np.uint8))
    groups = []
    for xyz, _, _, atlas in terrain.build(rec, motion, [], 0, 10, tmp_path):
        groups.append((xyz, atlas))
    assert len(groups) == 4
    for i, (xyz, atlas) in enumerate(groups):
        assert np.isfinite(xyz).all() and np.ptp(xyz[:, 2]) > 30
        np.testing.assert_allclose(atlas, 70 if i < 2 else 160, atol=2)


def test_consensus_rejects_an_uncorroborated_vertical_feature():
    region = np.s_[:, :]

    def observation(value):
        return terrain._Patch(region, None, np.ones((6, 7), "f"), None, np.full((6, 7, 3), value, np.uint8), "front")

    patches = [observation(v) for v in (119, 120, 121, 119, 255)]
    median, _ = terrain._consensus(patches, (6, 7))
    np.testing.assert_array_equal(median, 120)
    assert patches[-1].weight.max() < 0.001


def test_rear_registration_uses_observed_transverse_contrast():
    rows, cols = 128, 32
    image = np.full((rows, cols, 3), 110, np.uint8)
    image[30:34, 5:14] = 179
    image[53:56, :13] = 180
    image[75:80, 13:31] = 160
    weights = np.ones((rows, cols), "f")
    uv = np.zeros((rows, cols, 2), "f")
    front = terrain._Patch(np.s_[:, :], uv, weights, None, image, "front")
    rear = terrain._Patch(np.s_[:, :], uv, weights, None, np.roll(image, 17, axis=0), "back")
    tile = SimpleNamespace(x=np.linspace(-4, 4, cols), xyz=np.zeros((rows, cols, 3)))
    assert terrain._offset(tile, [front, rear]) == 17
    rear.color[:] = 128
    assert terrain._offset(tile, [front, rear]) == 0


def test_isolated_roadside_colour_is_removed_without_deleting_paint():
    x = np.arange(-10, 11, 0.5)
    tile = SimpleNamespace(x=x)
    median = np.full((144, len(x), 3), [80, 125, 94], "f")
    median[:, 14:16] = [180, 181, 173]
    median[58:66, 5:7] = [240, 53, 67]
    top = np.ones(median.shape[:2], "f")
    terrain._roadside(tile, median, top)
    np.testing.assert_array_equal(top[58:66, 5:7], 0)
    filled = terrain._fill(median, top)
    np.testing.assert_array_equal(filled[:, 14:16], median[:, 14:16])
    assert np.abs(filled[58:66, 5:7] - [80, 125, 94]).max() < 2


def test_front_only_static_pose_and_interrupt_release_reader(monkeypatch, tmp_path):
    rec, motion = drive(1, 0.0)
    closed = []
    stream = SimpleNamespace(size=(320, 204))
    rec.locate = lambda i, name: (stream, i) if name == "front" else (None, -1)

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def frame(self, stream, i):
            raise KeyboardInterrupt

    monkeypatch.setattr(terrain, "Reader", Reader)
    with pytest.raises(KeyboardInterrupt):
        next(terrain.build(rec, motion, [], 0, 1, tmp_path))
    assert closed == [True]


def test_decoder_overlap_matches_serial_and_does_not_repeat_frames(tmp_path, monkeypatch):
    rec, motion = drive(100, 1.1)
    stream = SimpleNamespace(size=(320, 204))
    rec.locate = lambda i, name: (stream, i) if name == "front" else (None, -1)
    frames, closed = [], []
    y, x = np.mgrid[:204, :320]
    pattern = (x + y + np.arange(3)[:, None, None] * 19).transpose(1, 2, 0).astype("uint8")

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def frame(self, stream, i):
            frames.append(i)
            return pattern + np.uint8(i)

    monkeypatch.setattr(terrain, "Reader", Reader)
    monkeypatch.setattr(terrain, "_PPM", 16)
    fast = list(terrain.build(rec, motion, [], 25, 82, tmp_path, workers=2))
    assert len(fast) == 2 and frames == sorted(set(frames))
    assert closed == [True]
    frames.clear()
    monkeypatch.setattr(terrain, "_native", lambda: None)
    reference = list(terrain.build(rec, motion, [], 25, 82, tmp_path))
    assert len(reference) == len(fast)
    for result, baseline in zip(fast, reference, strict=True):
        for lhs, rhs in zip(result, baseline, strict=True):
            np.testing.assert_array_equal(lhs, rhs)


def test_external_cancel_releases_pending_reader(tmp_path, monkeypatch):
    from threading import Event

    rec, motion = drive(100)
    stream = SimpleNamespace(size=(320, 204))
    rec.locate = lambda i, name: (stream, i) if name == "front" else (None, -1)
    cancel = Event()
    closed = []

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def frame(self, stream, i):
            cancel.set()
            return np.zeros((204, 320, 3), "uint8")

    monkeypatch.setattr(terrain, "Reader", Reader)
    with pytest.raises(KeyboardInterrupt):
        next(terrain.build(rec, motion, [], 30, 80, tmp_path, workers=2, cancel=cancel))
    assert closed == [True]
