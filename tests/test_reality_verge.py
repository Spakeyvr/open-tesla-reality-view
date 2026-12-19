"""Roadside relief, occlusion handling and export invariants."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import terrain, verge, world
from tsplat.reality.geometry import flat, lenses
from tsplat.reality.motion import Motion
from tsplat.reality.recording import Recording

cv2 = pytest.importorskip("cv2")


@pytest.fixture(autouse=True)
def serial_cv():
    threads = cv2.getNumThreads()
    cv2.setNumThreads(0)
    try:
        yield
    finally:
        cv2.setNumThreads(0 if threads == 1 else threads)


def _drive(count=56, step=1.0):
    i = np.arange(count)
    rec = Recording([], Fraction(36), i / 36, i == 0, [{}] * count, i * 0)
    rec.locate = lambda *_: (None, -1)
    motion = Motion(flat(0, i * step), i * 0.0, np.full(count, step * 36), i * step, np.zeros(4), {})
    return rec, motion


def test_survey_recovers_graded_ground_and_places_paint_in_metres(monkeypatch):
    # Simulate the calibrated fisheye observing a plane with 5% crossfall.
    # The white line is marked at x=17m. Flat projection would put it near 12m.
    rec, motion = _drive()
    name = "right_pillar"
    lens = lenses(motion.align)[name]
    w, h = 480, 310
    stream = SimpleNamespace(size=(w, h))
    rec.locate = lambda i, _: (stream, i)
    road = terrain._Road(motion, 0, len(rec.time), float(rec.fps))
    masks = terrain._Masks(rec, [], 0, len(rec.time))
    rays = lens.rays(np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1), stream.size)
    scale = (lens.centre[1] + 0.05 * (lens.centre[0] - 5)) / np.maximum(0.01, -rays[..., 1] - 0.05 * rays[..., 0])
    x, _, z = np.moveaxis((lens.centre + rays * scale[..., None]).astype("f"), -1, 0)
    texture = np.random.default_rng(42).integers(50, 180, size=(1024, 512), dtype="uint8")

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def frame(self, stream, i):
            gray = cv2.remap(texture, x * 5, (z + int(i) + 30) * 5, cv2.INTER_LINEAR)
            gray[abs(x - 17) < 0.45] = 235
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    monkeypatch.setattr(verge, "Reader", Reader)
    s = np.arange(6, 48, 0.25)
    offsets = np.arange(4, 24.01, 0.25)
    views = verge._views(rec, road, name, s)
    scores = verge._sweep(road, masks, name, lens, views, road.points(s, offsets), s)
    surface = verge._solve(scores, s[::2], offsets[::2])
    expected = -0.05 * (surface.x - 5)
    assert np.median(surface.support) > 0.8
    assert np.median(abs(surface.height - expected)) < 0.05
    rows, lateral, atlas = verge._texture(road, masks, name, lens, views, 1, surface, 20, 32)
    median = np.median(atlas[(rows >= 20) & (rows < 32), :, 1], axis=0)
    assert median.max() > 200
    assert abs(lateral[median > 195].mean() - 17) < 0.45


def test_vertical_colours_and_occlusions_do_not_cover_the_grass():
    color = np.full((480, 100, 3), [89, 140, 113], "f")
    color[:, 8:16] = 200
    color[212:233, 32:] = [53, 65, 69]
    color[281:311, 42:90] = [230, 15, 20]
    views = np.full(color.shape[:2], 7, "uint8")
    views[281:311, 42:90] = 0
    spread = np.full_like(views, 3, dtype="f")
    spread[212:233, 32:] = 28
    rectified = verge._clean(color, views, spread)
    assert np.min(rectified[:, 10, :3]) > 195
    assert np.min(rectified[218:226, 40:, 1]) > 130
    assert np.min(rectified[290:301, 50:81, 1]) > 130
    assert np.min(rectified[..., 3]) > 0.9


def test_absent_feeds_and_weak_parallax_leave_tiles_untouched(tmp_path, monkeypatch):
    rec, motion = _drive()
    rows = [dict(mesh="tile.mesh", texture="tile.jpg")]
    for name in rows[0].values():
        (tmp_path / name).write_bytes(b"untouched")
    span = range(16, 25)
    relief = verge.Relief()
    assert verge.enhance(tmp_path, rec, motion, [], span, iter(rows), None, relief=relief) == rows
    rec.locate = lambda i, _: (SimpleNamespace(size=(64, 48)), i)
    monkeypatch.setattr(verge, "_sweep", lambda *a, **_: np.zeros((len(verge._HEIGHTS), len(a[-1][::2]), 41), "f"))
    assert verge.enhance(tmp_path, rec, motion, [], span, rows, None, relief=relief) == rows
    for name in rows[0].values():
        assert (tmp_path / name).read_bytes() == b"untouched"
    assert relief(0, 20, 17) == 0


def test_interrupt_closes_decoder_and_publishes_nothing(tmp_path, monkeypatch):
    rec, motion = _drive()
    rec.locate = lambda i, _: (SimpleNamespace(size=(64, 48)), i)
    closed = []

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def frame(self, *_):
            raise KeyboardInterrupt

    monkeypatch.setattr(verge, "Reader", Reader)
    with pytest.raises(KeyboardInterrupt):
        verge.enhance(tmp_path, rec, motion, [], range(16, 25), [dict(mesh="x.mesh", texture="x.jpg")], None)
    assert closed == [True]
    assert not list(tmp_path.iterdir())


def test_independent_regions_share_edges_and_contacts(monkeypatch, tmp_path):
    rec, motion = _drive(step=0.73)
    motion.pos[:, 1] = 2.3 + motion.distance * 0.022
    road = terrain._Road(motion, 0, len(rec.time), float(rec.fps))
    rows = np.arange(-12, 72, 0.5)
    x = np.arange(4, 24.1, 0.5)
    support = np.ones_like(rows)
    field = np.zeros((len(rows), len(x), 4), "f")
    field[...] = [84, 139, 110, 1]
    measured = verge._Surface(rows, x, np.broadcast_to(-0.04 * (x - 5), (len(rows), len(x))), support)
    monkeypatch.setattr(verge, "_estimate", lambda *args: (measured, (rows, x, field)) if args[3] < 0 else None)
    relief = verge.Relief()
    pairs = []
    for span in (range(8, 24), range(24, 40)):
        tile = terrain._Tile(road, motion.distance[span.start], motion.distance[span.stop])
        image = np.full((tile.size[1], tile.size[0], 3), 125, "uint8")
        row = world.road(tmp_path, str(span.start), (*tile.mesh(), image))
        path = tmp_path / row["mesh"]
        old = np.fromfile(path, "<f4")
        assert verge.enhance(tmp_path, rec, motion, [], span, [row], None, relief=relief) == [row]
        new = np.fromfile(path, "<f4")
        n = row["vertices"] * 3
        np.testing.assert_array_equal(old[n:], new[n:])
        xyz = new[:n].reshape(-1, 49, 3)
        np.testing.assert_array_equal(old[:n].reshape(-1, 49, 3)[:, 18:], xyz[:, 18:])
        pairs.append(xyz)
        recovered = cv2.imread(str(tmp_path / row["texture"]))
        assert np.all(abs(recovered[:, 550:1500].astype(int) - 125) <= 1)
        assert np.median(recovered[:, 25:100, 0]) < 110
    np.testing.assert_array_equal(pairs[0][-1], pairs[1][0])
    s = motion.distance[24]
    offsets = np.arange(-24.0, 25.0)
    actual = pairs[0][-1, :, 1] - motion.pos[24, 1]
    np.testing.assert_allclose(relief(0, s, offsets), actual, atol=1e-5)
    assert relief(0, s, -21.5) < -0.6
    assert relief(1, s, -21.5) == 0


def test_verified_cache_roundtrip_and_rejection_of_bad_data(monkeypatch, tmp_path):
    rec, motion = _drive()
    road = terrain._Road(motion, 0, len(rec.time), float(rec.fps))
    span = range(16, 20)
    tile = terrain._Tile(road, span.start, span.stop)
    calls = []
    cache = tmp_path / "cache"

    def estimate(*args):
        calls.append(args[3])
        rows, x = np.arange(10.0, 30.0), np.arange(4.0, 25.0)
        field = np.zeros((len(rows), len(x), 4), "f")
        field[...] = [100, 150, 90, 1]
        height = np.broadcast_to(np.linspace(0, -0.5, len(x)), (len(rows), len(x)))
        return verge._Surface(rows, x, height, np.ones_like(rows)), (rows, x, field)

    def publish(name, key="base", background=128):
        image = np.full((tile.size[1], tile.size[0], 3), background, "uint8")
        row = world.road(tmp_path, name, (*tile.mesh(), image))
        relief = verge.Relief()
        verge.enhance(tmp_path, rec, motion, [], span, [row], cache, relief=relief, terrain_key=key)
        paths = [tmp_path / row[part] for part in ("mesh", "texture")]
        return [p.read_bytes() for p in paths], relief(0, 17.2, -19.2)

    monkeypatch.setattr(verge, "_estimate", estimate)
    cold = publish("first")
    assert cold[1] < -0.3
    assert publish("renamed") == cold
    assert len(calls) == 2

    directory = next((cache / "verge").iterdir())
    (directory / "tiles.json").write_text("{")
    assert publish("partial") == cold
    assert len(calls) == 4
    (directory / "0.jpg").write_bytes(b"corrupt")
    assert publish("invalid") == cold
    assert len(calls) == 6
    # Even a plausible-sized mesh must be checked against its digest.
    path = directory / "0.mesh"
    path.write_bytes(bytes(path.stat().st_size))
    assert publish("invalid-mesh") == cold
    assert len(calls) == 8
    publish("different-capture", key="different")
    publish("different-texture", background=123)
    assert len(calls) == 12


def test_weak_pavement_does_not_follow_disconnected_upper_features():
    # A distant wall behind textureless asphalt can produce a large, locally
    # credible match despite having no plausible connection to the road.
    s = np.arange(0, 100, 0.5)
    x = np.arange(4, 24.01, 0.5)
    h = verge._HEIGHTS[:, None, None]
    ground = -0.045 * (x - 5) + 0.04 * np.sin(s[:, None] / 8.0)
    score = np.exp(-0.5 * ((h - ground) / 0.06) ** 2)
    score *= np.where((x > 12) & (abs(s[:, None] - 50) < 23), 0.018, 0.65)
    stripe = (abs(s[:, None] - 50) < 14) & (x > 16)
    score += 0.105 * np.exp(-0.5 * ((h - 0.56) / 0.11) ** 2) * stripe
    prior = verge._solve(score.astype("f"), s, x)
    assert np.max(abs(prior.height[:, -1] - ground[:, -1])) < 0.2
    # Independently processed sections share at least the 38m survey halo.
    left = verge._solve(score[:, :176].astype("f"), s[:176], x)
    right = verge._solve(score[:, 24:].astype("f"), s[24:], x)
    edge = np.array([50.0])
    dx = np.arange(25)
    np.testing.assert_array_equal(verge._join(left, edge, dx), verge._join(right, edge, dx))


def test_two_worker_cancellation_does_not_publish_partial_results(tmp_path, monkeypatch):
    from threading import Event

    cancel = Event()
    rec, motion = _drive()
    rec.locate = lambda i, _: (SimpleNamespace(size=(160, 96)), i)
    closed = []

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def frame(self, *_):
            cancel.set()
            return np.zeros((96, 160, 3), "uint8")

    monkeypatch.setattr(verge, "Reader", Reader)
    with pytest.raises(KeyboardInterrupt):
        verge.enhance(
            tmp_path,
            rec,
            motion,
            [],
            range(17, 26),
            [dict(mesh="a.mesh", texture="a.jpg")],
            None,
            workers=2,
            cancel=cancel,
        )
    assert closed
    assert not list(tmp_path.iterdir())


def test_height_and_colour_match_portable_path(monkeypatch):
    rec, motion = _drive(35)
    stream = SimpleNamespace(size=(320, 204))
    rec.locate = lambda i, _: (stream, i)
    road = terrain._Road(motion, 0, len(rec.time), 36)
    masks = terrain._Masks(rec, [], 0, len(rec.time))
    name = "right_pillar"
    lens = lenses(motion.align)[name]
    s = np.arange(3, 32, 0.25)
    x = np.arange(4, 24.01, 0.25)
    views = verge._views(rec, road, name, s)
    grid = road.points(s, x)

    class Reader:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def frame(self, stream, i):
            return np.random.default_rng(i).integers(0, 256, (204, 320, 3), dtype="uint8")

    monkeypatch.setattr(verge, "Reader", Reader)
    scored = verge._sweep(road, masks, name, lens, views, grid, s)
    surface = verge._solve(scored, s[::2], x[::2])
    fast = verge._texture(road, masks, name, lens, views, 1, surface, 15, 20)[2]
    monkeypatch.setattr(terrain, "_native", lambda: None)
    reference = verge._sweep(road, masks, name, lens, views, grid, s)
    slow = verge._texture(road, masks, name, lens, views, 1, surface, 15, 20)[2]
    np.testing.assert_allclose(scored, reference, atol=1e-5)
    np.testing.assert_array_equal(fast, slow)
