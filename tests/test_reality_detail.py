"""Camera resampling checks using analytic pixel maps and a fake decoder."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import detail, survey

cv2 = pytest.importorskip("cv2")


@pytest.mark.parametrize("name", ["front", "left_pillar", "right_repeater", "back"])
def test_horizontal_field_and_pixel_centres_are_preserved(name):
    old = survey.pinhole(name)
    new = detail.pinhole(name, old)
    assert new.width / new.focal == pytest.approx(old.width / old.focal)
    assert new.width >= old.width
    y, x = np.indices(old.shape[::-1], dtype=np.float32)
    rect = SimpleNamespace(name=name, lens=old, map=np.dstack((x, y)), mask_map=np.dstack((x, y)) / 2, good=(x > 12))
    samples, mask, valid = detail.sampling(rect, new)
    assert samples.shape == (new.height, new.width, 2)
    positions = np.array([[new.width // 2, new.height // 2], [new.width // 5, new.height // 3]])
    expected = old.uv(new.rays(positions))
    assert np.all(valid[positions[:, 1], positions[:, 0]])
    np.testing.assert_allclose(samples[positions[:, 1], positions[:, 0]], expected, atol=0.02)
    np.testing.assert_allclose(mask[positions[:, 1], positions[:, 0]], expected / 2, atol=0.01)
    assert not valid[:, 1].any()
    assert not valid[-1].any()


@pytest.mark.parametrize("day", [True, False])
def test_measured_pixels_masks_and_adjusted_poses_survive_resampling(tmp_path, monkeypatch, day):
    w, h = 104, 60
    lens = survey.Pinhole(w, h, 120)
    source = np.full((h, w, 3), [109, 60, 33], np.uint8)
    shot = survey.Shot("back_000000702", 702, lens, np.diag([1, -1, -1]), np.array([3.5, 2.2, 55.0]))
    y, x = np.indices((h, w), dtype=np.float32)
    uv = np.dstack((x, y))
    rect = SimpleNamespace(name="back", lens=lens, map=uv, mask_map=uv, good=(x > 6), mask_size=(w, h))
    rec = SimpleNamespace(locate=lambda i, name: (SimpleNamespace(size=(w, h)), 4))
    masks = SimpleNamespace(paint=lambda *args: np.where((x > 40) & (x < 60), 0, 255).astype(np.uint8))
    read = []

    def frame(stream, index):
        read.append(index)
        return source

    monkeypatch.setattr(survey, "Rectify", lambda *args: rect)
    monkeypatch.setattr(survey, "Reader", lambda: nullcontext(SimpleNamespace(frame=frame)))
    monkeypatch.setattr(survey, "sky_mask", lambda bgr, keep: (y < 14) & (keep > 128))
    monkeypatch.setattr(detail, "lenses", lambda align: {"back": object()})
    white = [168, 180, 191] if day else None
    views = detail.resume_views(tmp_path, {"back": [shot]}, rec, SimpleNamespace(align=None), masks, white)
    assert read == [4]
    assert views["back"][0].info(1, 1) == shot.info(1, 1)
    assert (tmp_path / "sparse/images.txt").read_text() == shot.info(1, 1)
    image = cv2.imread(str(tmp_path / "images" / shot.filename))
    keep = cv2.imread(str(tmp_path / "images/masks" / (shot.stem + ".png")), cv2.IMREAD_GRAYSCALE)
    assert np.all(keep[:, :7] == 0) and np.all(keep[:, 41:60] == 0)
    assert keep[10, 89] == (232 if day else 0)
    assert keep[29, 89] == 255 and keep[-1, 89] == 0
    decoded = image[29, 89].astype(float)
    if day:
        decoded = (1 - decoded / 255) * white[::-1]
    np.testing.assert_allclose(decoded, source[29, 89], atol=3)
