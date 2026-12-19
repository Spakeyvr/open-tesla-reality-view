import json
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import lights
from tsplat.reality.geometry import lenses
from tsplat.reality.motion import START
from tsplat.reality.recording import Recording


def synthetic():
    fps = 30
    time = np.arange(540) / fps
    speed = np.where((time < 5) | (time >= 13), 7.0, 0.0)
    position = np.cumsum(speed / fps)
    rec = Recording([], fps, time, time == 0, [{} for _ in time], np.zeros(len(time), int))
    rec.locate = lambda i, c: (SimpleNamespace(size=(1920, 1080)), i)
    motion = SimpleNamespace(
        speed=speed,
        distance=position,
        pos=np.column_stack([0 * time, 0 * time, position]),
        basis=np.tile(np.eye(3), (len(time), 1, 1)),
        align=START.copy(),
    )
    span = rec.span()
    start, end, idx = next(lights._windows(rec, motion, span))
    point = np.array([5, 6, 92.0])
    color = (time[idx] >= 9).astype(int)
    target = point + np.outer(1 - 2 * color, [0, 0.36, 0])
    shape = np.array([1, 1080 / 1920])
    cam = lenses(START)["front"]
    uv = cam.project(target - motion.pos[idx], shape)
    blobs = np.column_stack([idx, uv / shape, color, 0.12 * cam.f / (target[:, 2] - position[idx])])
    return rec, motion, blobs, point, start, end


def test_reprojection_span_and_json(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    rec, motion, blobs, point, _, _ = synthetic()
    monkeypatch.setattr(lights, "_candidates", lambda *_: blobs)
    span = rec.span(start=7, duration=4)
    result = lights.measure(rec, motion, [], span, tmp_path)
    json.dumps(result, allow_nan=False)
    assert len(result) == 1
    head = result[0]
    np.testing.assert_allclose(head["xyz"], point * [1, 1, -1], atol=0.05)
    assert head["spacing"] == pytest.approx(0.36, abs=0.01)
    assert [r["state"] for r in head["runs"]] == ["red", "green"]
    assert head["runs"][0]["start"] == 0
    assert head["runs"][0]["end"] == pytest.approx(2, abs=0.1)
    assert head["runs"][-1]["end"] == 4


@pytest.mark.parametrize("reason", ["no_parallax", "steady", "overlap", "low"])
def test_ambiguous(monkeypatch, tmp_path, reason):
    pytest.importorskip("cv2")
    rec, motion, blobs, _, start, end = synthetic()
    if reason == "no_parallax":
        blobs = blobs[(blobs[:, 0] >= start) & (blobs[:, 0] < end)]
    if reason == "steady":
        blobs = blobs[blobs[:, 3] == 0]
    if reason == "overlap":
        red = blobs[(blobs[:, 0] >= start) & (blobs[:, 3] == 0)].copy()
        red[:, 0] += 90
        blobs = np.vstack([blobs, red])
    if reason == "low":
        blobs[:, 2] += 0.4
    monkeypatch.setattr(lights, "_candidates", lambda *_: blobs)
    assert lights.measure(rec, motion, [], rec.span(), tmp_path) == []


def test_color_components():
    cv2 = pytest.importorskip("cv2")
    image = np.zeros((480, 720, 3), np.uint8)
    for i, bgr in enumerate([(0, 0, 250), (60, 220, 10), (0, 185, 240)]):
        cv2.circle(image, (100 + i * 100, 200), 6, bgr, -1)
    assert sorted(lights._blobs(image)[:, 2].astype(int)) == [0, 1, 2]


def test_green_amber_red_and_missing_intervals():
    frames = np.arange(0, 200, 5)
    states = np.repeat([1, 2, 0], [16, 8, 16])
    blobs = np.zeros((len(frames), 5))
    blobs[:, 0] = frames
    blobs[:, 3] = states
    found = np.flatnonzero((frames < 145) | (frames > 170))
    runs = lights._runs(blobs, found, frames, range(200), 30)
    assert [row["state"] for row in runs] == ["green", "amber", "red", "red"]
    assert runs[-1]["start"] > runs[-2]["end"]


def test_unmoving_recording_never_claims_depth(tmp_path):
    pytest.importorskip("cv2")
    rec, motion, *_ = synthetic()
    motion.speed[:] = 0
    motion.distance[:] = 0
    assert lights.measure(rec, motion, [], rec.span(), tmp_path) == []
