"""Short-budget scene preparation, cache selection and bounded concurrency."""

import json
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import detect, quick, survey
from tsplat.reality import reconstruct as rc
from tsplat.reality.export import file_hash


@pytest.mark.parametrize("camera", quick.CAMS)
def test_quick_lenses_keep_calibration(camera):
    old, new = survey.pinhole(camera), quick.pinhole(camera)
    assert new.focal / new.width == pytest.approx(old.focal / old.width)
    assert new.width % 2 == new.height % 2 == 0


def test_measured_geometry_needs_no_depth_network():
    cv2 = pytest.importorskip("cv2")
    n, w, h = 8, 288, 144
    lens = survey.Pinhole(w, h, 225.0)
    rng = np.random.default_rng(108)
    plane = rng.integers(10, 245, size=(h, w + n * 9, 3), dtype="uint8")
    plane = cv2.GaussianBlur(plane, (3, 3), 0.6)
    mask = np.full((h, w), 255, np.uint8)
    mask[:7, :] = 232
    mask[:, 170:195] = 0
    data = []
    for i in range(n):
        pose = survey.Shot(f"front_{i:09d}", i, lens, np.diag([1.0, -1.0, -1.0]), np.array([i, 1.4, 0.0]))
        image = plane[:, i * 9 : i * 9 + w]
        data.append(quick.Exposure(pose, image, mask, None, None))
    motion = SimpleNamespace(pos=np.zeros((n, 3)))
    stop = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        xyz, rgb = quick.gather_points({"front": data}, pool, motion, np.zeros(3), stop)
        assert len(xyz) > 2000 and xyz.shape == rgb.shape
        assert np.mean(abs(xyz[:, 2] + 25) < 1.0) > 0.90
        stop.set()
        with pytest.raises(CancelledError):
            quick.gather_points({"front": data}, pool, motion, np.zeros(3), stop)


def test_separate_recording_caches(tmp_path):
    stream = SimpleNamespace(digest="abc", fps=36)
    rec = SimpleNamespace(clips=[SimpleNamespace(streams={"front": stream})])
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"one")
    for half in [True, False]:
        assert not detect.has_reference(rec, weights, tmp_path, 12, 1024)
        file = detect.instance_file(tmp_path, stream, 3, 1024, file_hash(weights), half)
        file.parent.mkdir(exist_ok=True)
        file.touch()
    assert detect.has_reference(rec, weights, tmp_path, 12, 1024)
    assert not detect.has_reference(rec, weights, tmp_path, 18, 1024)
    weights.write_bytes(b"two")
    assert not detect.has_reference(rec, weights, tmp_path, 12, 1024)


def test_auto_uses_only_complete_higher_detail_models(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "builder_key", lambda *args: args[-1])
    choices = rc.sources(tmp_path, None, None, None, "brush", 2380, 12, "auto")
    item = SimpleNamespace(support=range(2, 9))
    assert rc.select_source(choices, item)[1:] == ("fast", 2380)
    for root, mode, steps in reversed(choices[:-1]):
        dest = root / "2-9"
        dest.mkdir(parents=True)
        model = dest / "model.ply"
        model.write_bytes(mode.encode())
        assert rc.select_source(choices, item)[1] != mode
        (dest / "survey.json").write_text(json.dumps({"sha256": file_hash(model)}))
        assert rc.select_source(choices, item)[1:] == (mode, steps)
    model.write_bytes(b"truncated")
    assert rc.select_source(choices, item)[1] == "refined"
    fast = rc.sources(tmp_path, None, None, None, "brush", 625, 12, "fast")
    assert rc.select_source(fast, item)[1:] == ("fast", 625)


@pytest.mark.parametrize("cancel", [True, False])
def test_one_ahead_order_and_cancel(tmp_path, monkeypatch, cancel):
    rec = SimpleNamespace(groups=lambda: [(0, 9)])
    motion = SimpleNamespace(distance=np.arange(9))
    regions = [rc.Region(0, range(k, k + 3), range(k, k + 3), (k, k + 3)) for k in (0, 3, 6)]
    monkeypatch.setattr(rc, "regions", lambda *args: regions)
    monkeypatch.setattr(rc.brush, "path", lambda: sys.executable)
    monkeypatch.setattr(rc, "builder_key", lambda *args: args[-1])
    monkeypatch.setattr(rc, "terrain_key", lambda *args: "test")
    monkeypatch.setattr(rc.lights, "measure", lambda *args: [])
    monkeypatch.setattr(rc.signs, "build", lambda *args, **kw: [dict(frame=1)])
    monkeypatch.setattr(rc.world, "manifest", lambda *args: None)
    monkeypatch.setattr(rc.capture, "install", lambda *args: None)
    started, closed = threading.Event(), threading.Event()
    staged, fitted, packed = [], [], []

    def surface(*args):
        if cancel:
            assert args[-1].wait(4)
        closed.set()
        return [{}], dict(tracks=[])

    def prepare(location, rec, motion, masks, region, *args, **kw):
        location.mkdir()
        staged.append(region.core.start)
        if region.core.start == 3:
            started.set()
        return dict(origin=[0.0, 0.0, 0.0], views={"front": 3}, landmarks=10, sky=None)

    def fit(local, dest, meta, *args):
        assert threading.current_thread() is threading.main_thread()
        assert local.is_dir() and dest.is_dir()
        if not fitted:
            assert started.wait(4)
            assert staged == [0, 3]
            if cancel:
                raise KeyboardInterrupt
        fitted.append(local.name)
        return dest / "model.ply", meta

    def cloud(folder, name, *args, **kw):
        assert kw["panels"] == [dict(frame=1, group=0)]
        packed.append(name)
        return dict(count=100)

    monkeypatch.setattr(rc, "_surface", surface)
    monkeypatch.setattr(rc.quick, "prepare", prepare)
    monkeypatch.setattr(rc, "fit_region", fit)
    monkeypatch.setattr(rc.world, "cloud", cloud)

    def save():
        return rc.save(
            tmp_path / "out", rec, motion, [], [], range(9), tmp_path, 2380, 12, lambda *a: None, quality="auto"
        )

    if cancel:
        with pytest.raises(KeyboardInterrupt):
            save()
        assert not fitted and not packed
    else:
        report = save()
        assert report["gaussians"] == 300
        assert [x["start"] for x in report["regions"]] == [0, 3, 6]
        assert fitted == ["0-3", "3-6", "6-9"]
        assert packed == ["cloud-0", "cloud-1", "cloud-2"]
    assert closed.is_set()
    assert not list((tmp_path / "geometry" / "fast").glob("tmp*"))


@pytest.mark.parametrize("full,cached", [(True, False), (False, True), (False, False)])
def test_overlap_poses_only_with_complete_front_observations(tmp_path, monkeypatch, full, cached):
    from tsplat.reality import cli, motion, poses

    complete = range(600)
    trim = range(25, 30)
    rec = SimpleNamespace(span=lambda: complete)
    alignment_started = threading.Event()
    side_done = threading.Event()
    expect = complete if full or cached else range(90)
    options = dict(hz=12, size=1024, fp16=True)

    def exists(*args, **kw):
        assert not full
        assert args[3:] == (12, 1024) and kw["fp16"]
        return cached

    def refine(recording, initial, front, cache, *, cancel):
        assert initial == "initial" and tuple(front) == ("front",)
        alignment_started.set()
        assert side_done.wait(4)
        return "aligned"

    def observe(recording, span, weights, cache, *, front_ready, progress, **kwargs):
        assert span == expect and kwargs == options
        front_ready(("front",))
        assert alignment_started.wait(4)
        progress(0.5, "back")
        side_done.set()
        return ["front", "back"]

    monkeypatch.setattr(cli, "context", lambda *args: range(90))
    monkeypatch.setattr(motion, "estimate", lambda *a, **k: "initial")
    monkeypatch.setattr(poses, "refine", refine)
    monkeypatch.setattr(detect, "has_reference", exists)
    monkeypatch.setattr(detect, "observe", observe)
    answer = cli.measure_cameras(rec, complete if full else trim, tmp_path, None, options)
    assert answer == ("aligned", expect, ["front", "back"])


def test_interrupt_silhouettes_stops_parallel_camera_fit(tmp_path, monkeypatch):
    from tsplat.reality import cli, motion

    running = threading.Event()
    stopped = threading.Event()

    def estimate(*args, cancel):
        running.set()
        if cancel.wait(4):
            stopped.set()

    def observe(*args, **kwargs):
        assert running.wait(4)
        raise KeyboardInterrupt

    monkeypatch.setattr(motion, "estimate", estimate)
    monkeypatch.setattr(detect, "observe", observe)
    with pytest.raises(KeyboardInterrupt):
        cli.measure_cameras(SimpleNamespace(span=lambda: range(50)), range(50), tmp_path, None, {})
    assert stopped.is_set()
