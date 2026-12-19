"""Metric seed regressions on a known textured plane with no external media."""

from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import seeding
from tsplat.reality.survey import Pinhole, Shot

cv2 = pytest.importorskip("cv2")


def _plane(root, count=7, moving=True, texture=True):
    """Integer translations image a plane 25 metres in front of this pinhole."""
    width, height = 180, 104
    focal = 150.0
    lens = Pinhole(width, height, focal)
    active = []
    pixels = np.random.default_rng(108).integers(18, 227, (height, width + 6 * count, 3), dtype=np.uint8)
    pixels = cv2.GaussianBlur(pixels, (3, 3), 0.65)
    pixels[..., 0] //= 3
    if not texture:
        pixels[:] = 124
    masks = root / "images" / "masks"
    masks.mkdir(parents=True)
    (root / "images" / "front").mkdir()
    for i in range(count):
        x = i if moving else 0
        shot = Shot(f"front_{i:09d}", i, lens, np.diag([1.0, -1.0, -1.0]), np.array([x, 1.4, 0.0]))
        image = pixels[:, x * 6 : x * 6 + width]
        assert cv2.imwrite(str(root / "images" / shot.filename), image, [cv2.IMWRITE_JPEG_QUALITY, 98])
        mask = np.full((height, width), 255, np.uint8)
        mask[:5] = 0
        mask[:, 48:61] = 0
        mask[:12, 88:99] = 232
        assert cv2.imwrite(str(masks / f"{shot.stem}.png"), mask)
        active.append(shot)
    return {"front": active}, SimpleNamespace(pos=np.zeros((count, 3)))


def _depth(shot, image):
    # A constant prediction gives no information about metric scale.
    return np.ones((shot.lens.height // 2, shot.lens.width // 2), dtype="f")


def test_consensus_converts_relative_depth_despite_outliers():
    rng = np.random.default_rng(43)
    depth = rng.uniform(0.25, 7.0, 1000)
    metric = 0.021 * depth + 0.0037 + rng.normal(0, 0.0001, len(depth))
    metric[::3] = rng.uniform(0.01, 0.17, len(metric[::3]))
    solution = seeding._calibrate(depth, metric, np.ones(len(depth)))
    np.testing.assert_allclose(solution, [0.021, 0.0037], atol=0.0004)
    assert seeding._calibrate(np.ones(100), metric[:100], np.ones(100)) is None
    assert seeding._calibrate(depth, metric, np.zeros(1000)) is None


def test_metric_plane_recovery_rgb_and_training_masks(tmp_path, monkeypatch):
    shots, motion = _plane(tmp_path)
    monkeypatch.setattr(seeding.landmarks, "seeded", lambda *_args, **_kwargs: pytest.fail("Unexpected fallback"))
    xyz, rgb = seeding.seeded(tmp_path, shots, motion, np.zeros(3), _depth, maximum=1600)
    assert xyz.shape == rgb.shape == (1600, 3)
    assert np.isfinite(xyz).all() and rgb.dtype == np.uint8
    assert np.median(abs(xyz[:, 2] + 25)) < 0.5
    assert np.mean(abs(xyz[:, 2] + 25) < 1.0) > 0.90
    assert rgb[:, 0].mean() > 1.75 * rgb[:, 2].mean()
    for shot in shots["front"]:
        mask = cv2.imread(str(tmp_path / "images" / "masks" / f"{shot.stem}.png"), 0)
        near = (np.arange(shot.lens.height) - shot.lens.centre[1]) / shot.lens.focal
        assert not mask[near > 0.155].any()
        assert not mask[:, 48:61].any()
        assert mask[10, 90] == 232 and mask[44, 75] == 255


def test_no_seed_without_two_other_visible_exposures(tmp_path):
    shots, _ = _plane(tmp_path, 4)

    def frame(i, blocked=False):
        shot = shots["front"][i]
        image = cv2.imread(str(tmp_path / "images" / shot.filename))
        mask = seeding._read_mask(tmp_path, shot)
        if blocked:
            mask[:] = 0
        return seeding._prepare(shot, image, mask)

    ref = frame(0)
    assert not ref.valid[9, 94] and not ref.valid[:, 55].any()
    xyz, _, _ = seeding._fit(ref, [frame(1), frame(2, True), frame(3, True)], np.ones((24, 36), "f"), 1.4)
    assert not len(xyz)


@pytest.mark.parametrize("count,moving,texture", [(1, True, True), (7, False, True), (7, True, False)])
def test_insufficient_evidence_uses_existing_fallback(tmp_path, monkeypatch, count, moving, texture):
    shots, motion = _plane(tmp_path, count, moving, texture)
    result = (np.zeros((1, 3)), np.zeros((1, 3), np.uint8))

    def fallback(root, original, poses, offset, network, maximum):
        assert root == tmp_path and original is shots and poses is motion
        assert maximum == 101
        return result

    monkeypatch.setattr(seeding.landmarks, "seeded", fallback)
    assert (
        seeding.seeded(tmp_path, shots, motion, np.zeros(3), lambda *_: pytest.fail("Unneeded depth call"), 101)
        is result
    )


def test_interrupt_keeps_masks_and_restores_threads(tmp_path):
    shots, motion = _plane(tmp_path)
    original = {p: p.read_bytes() for p in (tmp_path / "images" / "masks").glob("*.png")}
    threads = cv2.getNumThreads()

    def interrupted(*_):
        assert cv2.getNumThreads() == 1
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        seeding.seeded(tmp_path, shots, motion, np.zeros(3), interrupted)
    assert all(p.read_bytes() == value for p, value in original.items())
    assert cv2.getNumThreads() == threads


def test_voxel_collision_preserves_highest_confidence():
    xyz = np.array([[0.02, 0, 1.0], [0.03, 0, 1.0], [1, 0, 2.0]])
    rgb = np.array([[0, 0, 0], [44, 88, 124], [120, 130, 140]], np.uint8)
    positions, pixels = seeding._compact(xyz, rgb, np.array([1.0, 8.0, 3.0]), 2)
    np.testing.assert_array_equal(positions, xyz[[1, 2]])
    np.testing.assert_array_equal(pixels, rgb[[1, 2]])
