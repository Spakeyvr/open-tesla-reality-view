"""Cross-checking 3D haze against several clear lines of sight."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import clearance, motion
from tsplat.reality.geometry import flat
from tsplat.reality.survey import TO_SCENE


def drive(distance=(0.0, 10.0, 20.0, 30.0), cut=None):
    d = np.asarray(distance)
    n = len(d)
    m = motion.Motion(flat(0, d), np.zeros(n), np.full(n, 10.0), d, motion.START.copy(), {})
    m.basis = np.tile(np.eye(3), (n, 1, 1))
    rec = SimpleNamespace(cut=np.arange(n) == 0)
    if cut is not None:
        rec.cut[cut] = True
    pixels = np.ones((n, clearance.HEIGHT * clearance.WIDTH), dtype=bool)
    samples = [(np.arange(n), np.full(n, 1.54), np.packbits(pixels, axis=1))]
    return m, clearance.Evidence.from_clips(rec, samples)


def cloud():
    # A diffuse isolated cluster, road, wire and off-camera blob, then a facade.
    points = [[35, 12, -230], [35, 0.3, -230], [23, 11, -210], [200, 21, -47]]
    points.extend([40 + i * 0.04, 10 + j * 0.03, -210] for i in range(4) for j in range(4))
    xyz = np.asarray(points, dtype=float)
    scale = np.full_like(xyz, 0.065)
    scale[[0, 1, 3]] = [0.55, 1.28, 5]
    scale[2] = [0.01, 0.01, 1.1]
    alpha = np.full(len(points), 0.67, dtype=np.float32)
    alpha[[0, 1, 3]] = 0.15
    return xyz, scale, alpha, np.abs(xyz[:, 2]), xyz[:, 1].copy()


def test_preserve_compact_surfaces_wires_and_ground():
    m, evidence = drive()
    points = cloud()
    before = points[2].copy()
    a = evidence.filter(*points, m, range(4))
    assert a[0] == 0
    np.testing.assert_array_equal(a[1:], before[1:])
    np.testing.assert_array_equal(points[2], before)
    # No dependence on absolute coordinates.
    shift = np.array([731, 17, -63])
    m.pos += shift
    translated = evidence.filter(points[0] + shift @ TO_SCENE, *points[1:], m, range(4))
    np.testing.assert_array_equal(translated, a)


def test_one_clear_sighting_is_insufficient():
    m, evidence = drive()
    points = cloud()
    evidence.packed[1:] = 0
    np.testing.assert_array_equal(evidence.filter(*points, m, range(4)), points[2])
    evidence.packed[2] = 255
    assert 0 < evidence.filter(*points, m, range(4))[0] < points[2][0]
    evidence.packed[3] = 255
    assert evidence.filter(*points, m, range(4))[0] == 0


def test_independent_views_do_not_cross_cuts_or_accumulate_on_a_stop():
    m, evidence = drive((0, 0, 0.2, 0.5, 1.5, 10, 20), cut=5)
    points = cloud()
    assert list(evidence.stations(m, range(5))) == [0]
    assert list(evidence.stations(m, range(5, 7))) == [5, 6]
    np.testing.assert_array_equal(evidence.filter(*points, m, range(5)), points[2])
    assert len(evidence.stations(m, range(7, 7))) == 0


def test_no_sky_or_no_surface_support_is_a_no_op():
    dark = clearance.mask(np.zeros((120, 200, 3), dtype=np.uint8))
    assert not dark.any()
    blank = [(np.array([0]), np.array([1.54]), dark[None])]
    assert clearance.Evidence.from_clips(None, blank) is None
    assert clearance.Evidence.from_clips(None, []) is None
    m, evidence = drive()
    small = tuple(a[:4] for a in cloud())
    np.testing.assert_array_equal(evidence.filter(*small, m, range(4)), small[2])


def test_truncated_view_or_recording_does_not_contribute():
    m, evidence = drive()
    # Only half the field is clear. Two points on opposite sides in front, one behind.
    left = np.indices((clearance.HEIGHT, clearance.WIDTH))[1] < clearance.WIDTH // 2
    evidence.packed[:] = np.packbits(left)
    xyz = np.array([[-35.0, 12, -230], [35, 12, -230], [0, 12, 150]])
    np.testing.assert_allclose(evidence.votes(xyz, m, evidence.stations(m, range(4))), [3, 0, 0], atol=1e-5)


@pytest.mark.parametrize("dense", (True, False))
def test_mask_reuses_motion_decode_and_cache(monkeypatch, tmp_path, dense):
    count = 40
    stream = SimpleNamespace(size=(200, 120), pts=np.arange(count), fps=36, digest="clip")
    rec = SimpleNamespace(cut=np.arange(count + 5) == 0, clips=[SimpleNamespace(first=5, streams={"front": stream})])
    decoded = []

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def frame(self, stream, j):
            decoded.append(j)
            return np.full((120, 200, 3), 207, dtype=np.uint8)

    monkeypatch.setattr(motion, "Reader", Reader)
    monkeypatch.setattr(motion, "flow_pairs", lambda a, b: np.ones((1, 4)))
    pairs, evidence = motion.correspondences(rec, tmp_path, range(5, count + 5), dense)
    first = np.arange(0, count - 3, 3 if dense else 15)
    np.testing.assert_array_equal(decoded, np.unique(np.r_[first, first + 3]))
    np.testing.assert_array_equal(pairs[:, 0], first + 5)
    np.testing.assert_array_equal(evidence.frames, [5, 20, 35])
    assert evidence.packed.shape == (3, clearance.HEIGHT * clearance.WIDTH // 8)
    np.testing.assert_allclose(evidence.aspects, 200 / 120)
    decoded.clear()
    cached, cached_evidence = motion.correspondences(rec, tmp_path, range(5, count + 5), dense)
    assert not decoded
    np.testing.assert_array_equal(cached, pairs)
    np.testing.assert_array_equal(cached_evidence.packed, evidence.packed)
    cancel = Event()
    cancel.set()
    with pytest.raises(KeyboardInterrupt):
        motion.correspondences(rec, tmp_path, range(5, count + 5), dense, cancel=cancel)

    path = next((tmp_path / "motion").glob("*.npz"))
    path.write_bytes(b"interrupted")
    rebuilt, checked = motion.correspondences(rec, tmp_path, range(5, count + 5), dense)
    assert decoded
    np.testing.assert_array_equal(rebuilt, pairs)
    np.testing.assert_array_equal(checked.packed, evidence.packed)


def test_no_extra_vote_when_reversing_back_to_a_previous_view():
    m, evidence = drive()
    m.pos[2:] = m.pos[:2]
    assert list(evidence.stations(m, range(4))) == [0, 1]
    del m.basis
    points = cloud()
    np.testing.assert_array_equal(evidence.filter(*points, m, range(4)), points[2])


def test_tile_uses_neighbours_from_both_sides_of_the_boundary():
    m, evidence = drive()
    points = cloud()
    # The only compact anchors are on the far side of the seam.
    points[1][4] = points[1][0]
    points[2][4] = 0.1
    owned = np.arange(len(points[0])) <= 4
    a = evidence.filter(*points, m, range(4), owned=owned)
    assert a[0] == 0
    assert a[4] == points[2][4]
    np.testing.assert_array_equal(a[owned], evidence.filter(*points, m, range(4))[owned])
    own_none = evidence.filter(*points, m, range(4), owned=~np.ones(len(owned), dtype=bool))
    np.testing.assert_array_equal(own_none, points[2])


def test_cancel_during_measurement_does_not_publish_a_cache(monkeypatch, tmp_path):
    cancel = Event()
    stream = SimpleNamespace(pts=np.arange(4), fps=36)
    target = tmp_path / "pairs.npz"

    def decode(stream, index):
        cancel.set()
        return np.full((120, 200, 3), 207, dtype=np.uint8)

    reader = SimpleNamespace(frame=decode)
    monkeypatch.setattr(motion, "flow_pairs", lambda a, b: np.empty((0, 4)))
    with pytest.raises(KeyboardInterrupt):
        motion._measurements(reader, stream, target, False, cancel)
    assert not target.exists()


def test_no_pairs_or_masks_when_the_clip_is_too_short(tmp_path):
    stream = SimpleNamespace(pts=np.arange(2), fps=36, digest="clip")
    rec = SimpleNamespace(clips=[SimpleNamespace(first=10, streams={"front": stream})])
    for span in (range(10), range(11, 12)):
        pairs, evidence = motion.correspondences(rec, tmp_path, span, True)
        assert pairs.shape == (0, 6)
        assert evidence is None


def daylight_scene():
    xyz = np.array([[x, 2.0, -20.0] for x in (4, 4.1, 4.2, 4.3, 5, 5.2, 5.4, 6, 8, 8, 8, 8, 8, 8, 8, 8)], dtype=float)
    xyz[3, 1] = 9
    scale = np.full_like(xyz, 0.1)
    scale[0] = 0.5
    alpha = np.full(len(xyz), 0.45, dtype=np.float32)
    alpha[1] = 0.96
    encoded = np.zeros_like(xyz)
    encoded[2, 1] = 0.6
    encoded[5] = 0.025
    # A bright patch touches a wall with textured anchors on the far side of the seam.
    encoded[9:] = 0.4
    return xyz, scale, alpha, encoded, np.full(len(xyz), 20.0), xyz[:, 1]


def test_empty_daylight_clumps_cannot_vouch_for_each_other():
    points = daylight_scene()
    a = points[2].copy()
    new = clearance.daylight_opacity(*points)
    assert new[0] == new[4] == 0
    assert 0 < new[5] < a[5]
    # Compact white feature, saturated colour, high point and a bright facade.
    np.testing.assert_array_equal(new[1:4], a[1:4])
    np.testing.assert_array_equal(new[8:], a[8:])
    np.testing.assert_array_equal(points[2], a)
    assert np.all((0 <= new) & (new <= a))


def test_daylight_filter_is_local_and_needs_surface_evidence():
    points = daylight_scene()
    a = points[2]
    all_pts = clearance.daylight_opacity(*points)
    subset = np.arange(len(a)) % 2 == 0
    for owned in (subset, ~subset, np.zeros(len(a), dtype=bool)):
        filtered = clearance.daylight_opacity(*points, owned=owned)
        np.testing.assert_array_equal(filtered, np.where(owned, all_pts, a))
    points[3][:] = 0
    np.testing.assert_array_equal(clearance.daylight_opacity(*points), a)


def test_ordinary_colours_are_untouched_monochrome_scene_is_valid(monkeypatch):
    from tsplat.reality import world

    xyz, scale, alpha, encoded, _, _ = daylight_scene()
    ply = SimpleNamespace(
        xyz=lambda: xyz,
        rgb=lambda: encoded,
        opacity=lambda: alpha,
        scales=lambda: scale,
        data={f"rot_{k}": np.full(len(alpha), float(k == 0)) for k in range(4)},
    )
    m, _ = drive()
    monkeypatch.setattr(world.support, "opacity", lambda x, s, q, a, d, h: a)
    args = ply, np.zeros(3), m, range(4)
    np.testing.assert_array_equal(world.point_data(*args)[4], alpha)
    assert world.point_data(*args, white=[160, 185, 175])[4][0] == 0
