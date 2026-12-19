"""Daylight conditioning must preserve camera masks and model colours."""

from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import contrast, reconstruct, survey
from tsplat.reality.motion import START


@pytest.mark.parametrize(
    "sky",
    [
        [],
        [[187, 190, 185]] * 2,
        [[51, 60, 75]] * 4,
        [[215, 120, 85]] * 5,
        [[179, 176, np.inf]] * 4,
        [[80, 90, 110], [240, 230, 240]] * 10,
    ],
)
def test_unreliable_daylight_is_a_no_op(sky):
    rgb = np.array([[5, 10, 124]], np.uint8)
    result, white = contrast.condition(None, None, sky, rgb, None, None, None)
    assert result is rgb and white is None
    assert contrast.decode(rgb, white) is rgb


def test_training_space_agrees_with_daylight_alpha_composite():
    white = contrast.reference([[155, 194, 201], [160, 191, 210], [167, 193, 205]])
    rgb = np.array([[44, 60, 40], [113, 42, 34], [124, 95, 169]], np.uint8)
    coverage = np.array([[0.08], [0.55], [0.94]])
    density = contrast.encode(rgb, white) / 255
    measured = coverage * rgb + (1 - coverage) * white
    np.testing.assert_allclose(contrast.decode(density * coverage, white) * 255, measured, atol=0.5)
    with pytest.raises(ValueError, match="daylight reference"):
        contrast.decode(density, [0, 256, 200])


def test_restored_sky_keeps_vehicle_exclusions_and_validity(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "images"
    (image / "front").mkdir(parents=True)
    (image / "masks").mkdir()
    w, h = 104, 60
    lens = survey.Pinhole(w, h, 120)
    shot = survey.Shot("front_000000000", 0, lens, np.eye(3), np.zeros(3))
    yy, xx = np.indices((h, w), dtype=np.float32)
    rect = SimpleNamespace(mask_map=np.dstack((xx, yy)), mask_size=(w, h), good=(xx > 6))
    rec = SimpleNamespace(locate=lambda i, name: (SimpleNamespace(size=(w, h)), 0))
    monkeypatch.setattr(survey, "Rectify", lambda *args: rect)
    monkeypatch.setattr(survey, "sky_mask", lambda bgr, valid: np.ones((h, w), dtype=bool))
    masks = SimpleNamespace(paint=lambda *args: np.where((xx > 40) & (xx < 60), 0, 255).astype(np.uint8))
    keep = np.zeros((h, w), dtype=np.uint8)
    keep[32:42, 60:80] = 255
    scene = np.full((h, w, 3), [103, 58, 31], dtype=np.uint8)
    path = image / "masks" / (shot.stem + ".png")
    assert cv2.imwrite(str(path), keep)
    assert cv2.imwrite(str(image / shot.filename), scene, [cv2.IMWRITE_JPEG_QUALITY, 100])
    rgb = np.array([scene[0, 0, ::-1]])
    result, white = contrast.condition(
        tmp_path, {"front": [shot]}, np.tile([166, 173, 209], (5, 1)), rgb, rec, SimpleNamespace(align=START), masks
    )
    verify = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert np.all(verify[:, :7] == 0)  # outside the optical cone
    assert np.all(verify[:, 41:60] == 0)  # traffic mask
    assert np.all(verify[30:] == keep[30:])  # lower surface
    assert verify[12, 72] == 232
    readback = cv2.imread(str(image / shot.filename))
    assert readback[12, 72].max() < 4
    np.testing.assert_allclose(readback[38, 72, ::-1], result[0], atol=4)
    np.testing.assert_allclose(contrast.decode(result / 255, white) * 255, rgb, atol=0.5)


def test_refined_survey_does_not_replace_standard_cache(tmp_path):
    exe = tmp_path / "trainer"
    exe.write_bytes(b"fixture")
    a = np.zeros(3)
    rec = SimpleNamespace(clips=[], cut=np.zeros(1, bool))
    motion = SimpleNamespace(pos=a, basis=a, distance=a, align=a)
    args = (rec, motion, [], exe, 8800, 12.0)
    assert reconstruct.builder_key(*args) == reconstruct.builder_key(*args, "standard")
    assert reconstruct.builder_key(*args) != reconstruct.builder_key(*args, "refined")
    assert len({reconstruct.builder_key(*args, q) for q in ["standard", "refined", "detail"]}) == 3
    with pytest.raises(ValueError, match="quality"):
        reconstruct.builder_key(*args, "unknown")
