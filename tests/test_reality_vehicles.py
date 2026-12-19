"""Portable world-space traffic and an optional offline WebGL integration test."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from tsplat.reality import tracking, vehicles
from tsplat.reality.geometry import flat
from tsplat.reality.shape import PRIOR
from tsplat.reality.surface_mesh import build
from tsplat.render import chromium_args


@pytest.fixture
def sample(tmp_path, monkeypatch):
    n = 4
    rec = SimpleNamespace(time=np.arange(n) / 30, cut=np.array([True, False, False, False]))
    motion = SimpleNamespace(pos=np.zeros((n, 3)), angle=np.zeros(n), align=np.zeros(4))
    near = tracking.Track(1, 1, PRIOR[1], 0, flat(np.arange(n) * 3, 8 + np.arange(n)), np.zeros(n), np.zeros(n), [])
    far = replace(near, uid=2, centres=flat(np.zeros(n), 14.0))

    def prepare(rec, tracks, rig, cache):
        paths = {}
        for t in tracks:
            path = tmp_path / f"{t.uid}.png"
            color = (242, 20, 20) if t.uid == 1 else (20, 20, 242)
            Image.new("RGB", build(t.kind, t.size, 112).atlas_size, color).save(path)
            paths[t.uid] = (path, 112)
        return paths

    monkeypatch.setattr(vehicles.texture, "prepare", prepare)
    return rec, motion, [near, far]


def test_clipped_intervals_layout_and_wheels(sample, tmp_path):
    rec, motion, tracks = sample
    inactive = replace(tracks[0], uid=3, centres=tracks[0].centres[:1])
    tracks[1] = replace(tracks[1], first=2, centres=tracks[1].centres[2:], angles=tracks[1].angles[2:])
    data = vehicles.write(tmp_path, rec, motion, [*tracks, inactive], range(1, 4), tmp_path)
    assert json.loads(json.dumps(data)) == data
    rows = data["tracks"]
    assert [(t["id"], t["first"], t["count"]) for t in rows] == [(1, 0, 3), (2, 1, 2)]
    assert [t["kind"] for t in rows] == [tr.kind for tr in tracks]
    assert not (tmp_path / "vehicles" / "3.png").exists()
    blob = (tmp_path / data["file"]).read_bytes()
    for tr in rows:
        assert tr["offset"] % 4 == 0
        poses = np.frombuffer(blob, "<f4", count=9 * tr["count"], offset=tr["offset"]).reshape(-1, 9)
        off = tr["offset"] + poses.nbytes
        vertices = np.frombuffer(blob, "<f4", count=8 * tr["vertices"], offset=off).reshape(-1, 8)
        indices = np.frombuffer(blob, "<u2", count=tr["indices"], offset=off + vertices.nbytes)
        assert np.isfinite(vertices).all() and indices.max() < len(vertices)
        assert np.any(vertices[:, 6] < 0) and np.any(vertices[:, 6] > 0)
        assert np.all(abs(vertices[:, 6:]) < 1)
        if tr["id"] == 1:
            np.testing.assert_allclose(poses[:, :3], tracks[0].centres[1:] * [1, 1, -1])
            np.testing.assert_allclose(poses[:, 7], np.arange(1, 4) / tr["radius"], rtol=1.0e-6)
            assert np.all(poses[:, 8] == 1)
    assert vehicles.write(tmp_path, rec, motion, [], range(4), tmp_path) == {"tracks": []}
    with pytest.raises(ValueError):
        vehicles.write(tmp_path, rec, motion, tracks, range(0, 4, 2), tmp_path)


@pytest.mark.parametrize("graded", [False, True])
def test_world_orientation_and_elevation(sample, graded):
    rec, motion, tracks = sample
    motion.pos[:] = [1.0, 2.0, 3.0]
    motion.angle[:] = 0.53
    pitch = 0.1 if graded else 0.0
    matrix = Rotation.from_euler("YX", [0.53, pitch]).as_matrix()
    if graded:
        motion.basis = np.tile(matrix, (len(rec.time), 1, 1))
    track = replace(tracks[1], angles=np.full(4, -0.23))
    rows = vehicles._poses(track, rec, motion, 0.33)
    invert = np.diag([1.0, 1.0, -1.0])
    expected = invert @ (motion.pos[0] + matrix @ track.centres[0])
    np.testing.assert_allclose(rows[0, :3], expected, atol=1.0e-5)
    forward = Rotation.from_quat(rows[0, 3:7]).apply([0.0, 0.0, -1.0])
    np.testing.assert_allclose(
        forward, invert @ matrix @ Rotation.from_euler("y", -0.23).apply([0, 0, 1.0]), atol=1.0e-6
    )
    assert np.all(rows[:, 7] == 0)


def test_footprint_intersection_independent_of_class(sample):
    _, _, (a, b) = sample
    b = replace(b, kind=3, centres=a.centres + flat(2.5, 0))
    assert np.all(tracking._penetration(a, b) < 0)
    turning = replace(b, angles=np.full(len(a.angles), np.pi / 2))
    assert np.all(tracking._penetration(a, turning) > 0)
    assert not len(tracking._penetration(a, replace(b, first=a.stop)))


@pytest.mark.parametrize("antialias", [True, False])
def test_webgl_depth_motion_scrub_and_disposal(sample, tmp_path, antialias):
    playwright = pytest.importorskip("playwright.sync_api")
    rec, motion, tracks = sample
    data = vehicles.write(tmp_path, rec, motion, tracks, range(4), tmp_path)
    root = Path(__file__).resolve().parents[1] / "viewer"
    paths = {"road-users.js": root / "road-users.js", data["file"]: tmp_path / data["file"]}
    for name in ("three.module.min.js", "three.core.min.js"):
        paths[name] = root / "vendor" / "three" / name
    for t in data["tracks"]:
        paths[t["atlas"]] = tmp_path / t["atlas"]

    def serve(route):
        key = route.request.url.removeprefix("http://traffic.invalid/")
        if not key:
            route.fulfill(body="<body></body>", content_type="text/html")
        elif key in paths:
            route.fulfill(path=paths[key])
        else:
            route.abort()

    with playwright.sync_playwright() as pw:
        try:
            executable = os.environ.get("OTRV_TEST_CHROMIUM")
            browser = pw.chromium.launch(
                headless=True,
                args=chromium_args(True),
                channel=None if executable else "chromium",
                executable_path=executable,
                handle_sigint=False,
            )
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc) and not os.getenv("OTRV_REQUIRE_RENDER_TEST"):
                pytest.skip("Playwright Chromium is not installed")
            raise
        try:
            page = browser.new_page()
            page.route("**/*", serve)
            page.goto("http://traffic.invalid/")
            result = page.evaluate(
                """async ([data,antialias])=>{
              const T=await import('./three.module.min.js');
              const {roadUsers}=await import('./road-users.js');
              const scene=new T.Scene();
              const camera=new T.PerspectiveCamera(42,1,.25,450);
              camera.position.set(0,.8,0);
              const renderer=new T.WebGLRenderer({antialias});
              renderer.setSize(128,128);
              const gl=renderer.getContext();
              const samples=gl.getParameter(gl.SAMPLES);
              const users=await roadUsers(T,scene,data,location.href,samples);
              function pixel(j) {
                users.setFrame(j);
                renderer.render(scene,camera);
                const rgba=new Uint8Array(4);
                gl.readPixels(64,64,1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
                return Array.from(rgba);
              }
              const first=pixel(0);
              const second=pixel(1);
              const spin=scene.children[0].material.uniforms.spin.value.x;
              pixel(.5);
              const x=scene.children[0].position.x;
              const repeat=pixel(0);
              scene.children[0].material.uniforms.visibility.value=.5;
              renderer.render(scene,camera);
              const faded=new Uint8Array(4);
              gl.readPixels(64,64,1,1,gl.RGBA,gl.UNSIGNED_BYTE,faded);
              users.dispose();
              renderer.render(scene,camera);
              const stats=[scene.children.length,renderer.info.memory.textures,
                 renderer.info.memory.geometries,gl.getError()];
              renderer.dispose();
              return {first,second,repeat,x,spin,stats,samples,faded:Array.from(faded)};
            }""",
                [data, antialias],
            )
        finally:
            browser.close()
    assert result["first"][0] > 210 and result["second"][2] > 210
    assert result["first"] == result["repeat"]
    if result["samples"] > 1:
        assert 60 < result["faded"][0] < 190
        assert 60 < result["faded"][2] < 190
    assert result["spin"] < 0.9 and result["x"] == pytest.approx(1.5)
    assert result["stats"] == [0, 0, 0, 0]


def test_road_contacts_pin_a_parked_car_on_a_grade(sample):
    rec, motion, tracks = sample
    n = 48
    motion.distance = np.linspace(0, 20, n)
    motion.angle = np.zeros(n)
    motion.pos = flat(np.zeros(n), motion.distance)
    motion.pos[:, 1] = 0.03 * motion.distance
    # Camera suspension changes cannot make the adjacent car bounce.
    motion.basis = Rotation.from_euler("x", np.linspace(-0.08, 0.08, n)[:, None]).as_matrix()
    road = vehicles._Contacts(motion, 0, n, 30.0)
    car = replace(tracks[0], centres=flat(3.0, 10.0 - motion.distance), angles=np.zeros(n))
    mesh = build(car.kind, car.size, 112)
    p, axes = road.pose(car, mesh)
    np.testing.assert_allclose(p, np.tile([3.0, 0.30, 10.0], (n, 1)), atol=1.0e-7)
    np.testing.assert_allclose(axes[:, 1, 2] / axes[:, 2, 2], 0.03, atol=1.0e-7)


def test_vehicle_joins_the_measured_surface_of_a_lower_carriageway(sample):
    _, motion, tracks = sample
    n = 48
    motion.distance = np.linspace(0, 20, n)
    motion.angle = np.zeros(n)
    motion.pos = flat(np.zeros(n), motion.distance)

    def relief(start, s, x):
        assert start == 0
        return np.where(x < -8, -0.5 - 0.02 * s, 0)

    road = vehicles._Contacts(motion, 0, n, 30.0, relief)
    car = replace(tracks[0], centres=flat(-18.0, 10.0 - motion.distance), angles=np.full(n, np.pi))
    mesh = build(car.kind, car.size, 112)
    p, axes = road.pose(car, mesh)
    np.testing.assert_allclose(p, np.tile([-18.0, -0.7, 10.0], (n, 1)), atol=1e-7)
    np.testing.assert_allclose(axes[:, 1, 2] / axes[:, 2, 2], -0.02, atol=1e-7)


def test_overlapping_track_ends_are_trimmed_but_a_duplicate_is_removed(sample):
    _, _, (a, b) = sample
    n = 24
    a = replace(a, centres=np.zeros((n, 3)), angles=np.zeros(n), opacity=np.ones(n))
    path = np.tile([0.0, 0.0, 8.0], (n, 1))
    path[:3, 2] = 4.0
    obs = [SimpleNamespace(index=i) for i in range(n)]
    b = replace(b, centres=path, angles=np.zeros(n), opacity=np.ones(n), observations=obs)
    kept = tracking._unobstructed(b, [a])
    assert kept.first == 3 and kept.stop == n
    assert kept.observations[0].index == 3
    assert tracking._unobstructed(a, [a]) is None
