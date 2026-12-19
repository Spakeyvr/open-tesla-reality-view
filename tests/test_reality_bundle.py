"""Known-geometry checks for the masked survey bundle fit."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tsplat.reality import bundle
from tsplat.reality.survey import Pinhole, Shot

cv2 = pytest.importorskip("cv2")


def _synthetic(count=26):
    """Two rigid pinholes passing a static scene, with known attitude error."""
    focal = Pinhole(960, 512, 690.0)
    shots = {}
    for name, offset in (("port", -0.7), ("starboard", 0.7)):
        shots[name] = [
            Shot(f"{name}_{i:09d}", i, focal, np.eye(3), np.array([i + offset, 0.0, 0.0])) for i in range(count)
        ]
    rig = bundle._Rig.from_shots(shots)
    phase = np.linspace(0, 2 * np.pi, count)
    angles = np.deg2rad(np.column_stack([0.155 * np.sin(phase * 2), 0.09 * np.sin(phase * 3), 0.06 * np.sin(phase)]))
    truth = rig.rotated(angles)
    rng = np.random.default_rng(108)
    cloud = rng.uniform([-5.0, -7.0, 34.0], [30.0, 7.0, 60.0], (175, 3))
    uv = np.array([focal.uv((cloud - c) @ axis) for c, axis in zip(truth.centre, truth.axis, strict=True)])
    uv += rng.normal(0, 0.075, uv.shape)
    matches = []
    for i in range(count * 2):
        neighbours = [i + 1] if (i + 1) % count else []
        if i < count:
            neighbours.append(i + count)
        for j in neighbours:
            p, q = uv[i], uv[j]
            ok = ((p > 0) & (q > 0) & (p < focal.shape) & (q < focal.shape)).all(axis=1)
            matches.append(np.column_stack((np.tile([i, j], (ok.sum(), 1)), p[ok], q[ok])))
    return shots, np.concatenate(matches), truth


def _survey(folder, shots):
    sparse = folder / "sparse"
    sparse.mkdir()
    lines = []
    for camera, views in enumerate(shots.values()):
        for v in views:
            lines.append(v.info(7 + 3 * len(lines), 11 + camera * 7))
    (sparse / "images.txt").write_text("".join(reversed(lines)))
    (sparse / "cameras.txt").write_text("unchanged calibration\n")
    return sparse / "images.txt"


def _identity(text):
    return [(v[0], v[8], v[9]) for line in text.splitlines() if (v := line.split())]


def test_refinement_recovers_common_attitude_without_editing_optics_or_baseline(tmp_path, monkeypatch):
    shots, matches, truth = _synthetic()
    path = _survey(tmp_path, shots)
    initial = path.read_text()
    monkeypatch.setattr(bundle, "_matches", lambda *_: matches)
    result = bundle.refine(tmp_path, shots)
    assert result is not shots
    assert path.read_text() != initial
    assert _identity(path.read_text()) == _identity(initial)
    assert path.with_name("cameras.txt").read_text() == "unchanged calibration\n"
    old = bundle._Rig.from_shots(shots)
    rig = bundle._Rig.from_shots(result)

    def gap(axes):
        return Rotation.from_matrix(axes.transpose(0, 2, 1) @ truth.axis).magnitude()

    assert np.median(gap(rig.axis)) < 0.45 * np.median(gap(old.axis))
    np.testing.assert_array_equal(old.focal, rig.focal)
    np.testing.assert_allclose(rig.pivot, old.pivot, atol=1.0e-10)
    np.testing.assert_array_equal(rig.axis[[0, -1]], old.axis[[0, -1]])
    for a, b in zip(result["port"], result["starboard"], strict=True):
        np.testing.assert_allclose(a.axis.T @ b.axis, np.eye(3), atol=1.0e-10)
        np.testing.assert_allclose(a.axis.T @ (b.centre - a.centre), [1.4, 0.0, 0.0], atol=1.0e-10)
    for active in shots.values():
        for v in active:
            np.testing.assert_array_equal(v.axis, np.eye(3))


def test_unreliable_or_stationary_surveys_are_unchanged(tmp_path, monkeypatch):
    shots, matches, _ = _synthetic()
    path = _survey(tmp_path, shots)
    initial = path.read_bytes()
    assert bundle.refine(tmp_path, shots) is shots  # Missing exposures.
    for p in (matches[:20], np.zeros((330, 6))):
        monkeypatch.setattr(bundle, "_matches", lambda *_, pairs=p: pairs)
        assert bundle.refine(tmp_path, shots) is shots
    for active in shots.values():
        for shot in active:
            shot.centre[:] = active[0].centre
    monkeypatch.setattr(bundle, "_matches", lambda *_: pytest.fail("No translational baseline"))
    assert bundle.refine(tmp_path, shots) is shots
    assert path.read_bytes() == initial


def test_holdout_rejects_wrong_direction_and_stationary_solution():
    shots, matches, truth = _synthetic()
    rig = bundle._Rig.from_shots(shots)
    obs = bundle._usable(rig, bundle._link(rig, matches))
    assert obs is not None
    assert bundle._improves(rig, truth, obs)
    assert not bundle._improves(truth, rig, obs)
    assert not bundle._improves(rig, rig, obs)


def test_partial_metadata_never_replaced(tmp_path):
    shots, _, truth = _synthetic()
    path = _survey(tmp_path, shots)
    original = path.read_text().replace("port_", "missing_", 1)
    path.write_text(original)
    assert bundle._write(path, shots, truth) is shots
    assert path.read_text() == original


def test_interrupt_keeps_original_metadata_and_thread_limit(tmp_path, monkeypatch):
    shots, _, _ = _synthetic()
    path = _survey(tmp_path, shots)
    original = path.read_bytes()
    n = cv2.getNumThreads()

    def interrupt(*_):
        assert cv2.getNumThreads() <= 3
        raise KeyboardInterrupt

    monkeypatch.setattr(bundle, "_matches", interrupt)
    with pytest.raises(KeyboardInterrupt):
        bundle.refine(tmp_path, shots)
    assert cv2.getNumThreads() == n
    assert path.read_bytes() == original


def test_rectified_mount_lever_arms_have_one_pivot():
    from tsplat.reality.geometry import MOUNT
    from tsplat.reality.survey import TO_SCENE, pinhole

    frames = np.arange(9)
    car = np.column_stack([np.zeros((9, 2)), 2.0 * frames])
    bases = Rotation.from_rotvec(np.column_stack([frames * 0.002, frames * 0.015, -frames * 0.013])).as_matrix()
    shots = {}
    for name in ("front", "left_pillar", "back"):
        mount = MOUNT[name]
        local = Rotation.from_euler("y", mount[0], degrees=True).as_matrix() @ np.diag([1, -1, 1])
        shots[name] = [
            Shot(
                f"{name}_{i:09d}",
                i,
                pinhole(name),
                TO_SCENE @ bases[i] @ local,
                TO_SCENE @ (car[i] + bases[i] @ mount[3]),
            )
            for i in frames
            if name == "front" or i % 2 == 0
        ]
    rig = bundle._Rig.from_shots(shots)
    np.testing.assert_allclose(rig.pivot, car @ TO_SCENE.T, atol=1.0e-10)
    np.testing.assert_allclose(rig.distance, 2.0 * frames, atol=1.0e-10)


def test_masked_pixels_do_not_generate_survey_features(tmp_path):
    lens = Pinhole(240, 150, 144.0)
    view = Shot("left_pillar_000000001", 1, lens, np.eye(3), np.zeros(3))
    folder = tmp_path / "images"
    (folder / "left_pillar").mkdir(parents=True)
    (folder / "masks").mkdir()
    image = np.random.default_rng(42).integers(0, 256, (150, 240), dtype=np.uint8)
    mask = np.full_like(image, 255)
    mask[:, 120:] = 0
    assert cv2.imwrite(str(folder / view.filename), image)
    assert cv2.imwrite(str(folder / "masks" / f"{view.stem}.png"), mask)
    uv, _ = bundle._describe(tmp_path, view, cv2.SIFT_create(nfeatures=300))
    assert np.all(uv[:, 0] < 120) and np.all(uv[:, 1] < 98)
