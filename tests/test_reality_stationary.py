"""Simulate independent fisheye observations of parked and moving pickups."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import fit, tracking
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import flat, lenses, yaw
from tsplat.reality.motion import Motion
from tsplat.reality.shape import PRIOR, outline
from tsplat.reality.tracking import Hit

cv2 = pytest.importorskip("cv2")


def _observe(i, camera, lens, xyz):
    width, height = shape = (768, 496)
    uv = lens.project(xyz, shape, extend=True)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 255)
    x, y, w, h = cv2.boundingRect(mask)
    assert w > 8 and h > 8
    box = np.array([x, y, x + w, y + h], float)
    crop = cv2.imencode(".png", mask[y : y + h, x : x + w])[1].tobytes()
    return Observation(i, camera, 7, 0.94, box, shape, np.zeros((3, 3)), crop)


def _measure(truth):
    # Drive a camera around the vehicle. Measurements are generated from
    # projected points, without feeding object yaw into the solver.
    rig = lenses()
    n = len(truth)
    time = np.linspace(0, 4, n)
    heading = np.linspace(0.7, -0.94, n)
    relative = flat(-np.linspace(10, 7, n), np.linspace(5, -4, n))
    origins = flat(truth[:, 0], truth[:, 1]) - yaw(relative, heading)
    motion = Motion(origins, heading, np.zeros(n), np.zeros(n), np.zeros(4), {})
    hits = []
    for i, pose in enumerate(truth):
        camera = "left_pillar" if i < 2 * n // 3 else "left_repeater"
        xyz = relative[i] + yaw(outline(2) * PRIOR[2], pose[2] - heading[i])
        obs = _observe(i, camera, rig[camera], xyz)
        hits.append(Hit(obs, relative[i], 2, 0.02, obs.box[0] == 0 or obs.box[2] == obs.shape[0]))
    return rig, hits, motion, SimpleNamespace(time=time)


@pytest.mark.parametrize("heading", [1.71, 1.71 + np.pi])
def test_one_world_pose_and_correct_end_of_pickup(heading):
    truth = np.tile([7.0, 17.0, heading], (32, 1))
    rig, hits, motion, rec = _measure(truth)
    drift = truth.copy()
    drift[:, 0] += np.linspace(-0.48, 0.6, len(hits))
    drift[:, 2] += np.linspace(0.24, -2.96, len(hits))
    ev = fit.Evidence(hits, 2, rig, motion)
    poses, dims = fit._parked(ev, drift, PRIOR[2], PRIOR[2], rec.time, np.arange(len(hits)))
    np.testing.assert_allclose(poses[:, :2], truth[:, :2], atol=0.08)
    assert np.ptp(poses[:, 2]) < 1e-8
    assert np.cos(poses[0, 2] - heading) > 0.999
    np.testing.assert_allclose(dims, PRIOR[2], rtol=0.05)


def test_real_slow_turn_is_preserved():
    a = np.linspace(0.25, 1.2, 32)
    truth = np.column_stack([7 - 7 * np.cos(a), 17 + 7 * np.sin(a), a])
    rig, hits, motion, rec = _measure(truth)
    ev = fit.Evidence(hits, 2, rig, motion)
    assert fit._parked(ev, truth, PRIOR[2], PRIOR[2], rec.time, np.arange(len(hits))) is None


def test_departure_is_not_averaged_into_a_stop():
    truth = np.tile([7.0, 17.0, 1.71], (40, 1))
    truth[-9:, 0] += np.linspace(0, 2.7, 9)
    truth[-9:, 2] += np.linspace(0, 0.24, 9)
    rig, hits, motion, rec = _measure(truth)
    ev = fit.Evidence(hits, 2, rig, motion)
    assert fit._parked(ev, truth, PRIOR[2], PRIOR[2], rec.time, np.arange(len(hits))) is None


def _hits(camera, frames, x=-8.0, z=2.0, bright=0.0):
    rows = []
    for i in frames:
        color = np.full((3, 3), bright)
        obs = Observation(i, camera, 7, 0.92, np.array([25.0, 120.0, 425.0, 220.0]), (768, 496), color, b"")
        rows.append(Hit(obs, flat(x, z - i * 0.25), 2, 0.08, False))
    return rows


@pytest.mark.parametrize(
    "camera,x,count", [("left_repeater", -8.0, 1), ("left_pillar", -8.0, 2), ("left_repeater", -4.0, 2)]
)
def test_shared_exposure_handoff_requires_independent_cameras_and_tangent_agreement(camera, x, count):
    n = 21
    motion = Motion(np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(4), {})
    rec = SimpleNamespace(time=np.arange(n) / 30, cut=np.zeros(n, bool))
    groups = [_hits("left_pillar", range(11)), _hits(camera, range(10, 21), x=x)]
    linked = tracking.link(groups, rec, motion)
    assert len(linked) == count
    assert sum(map(len, linked)) == 22


def test_long_vehicle_requires_consistent_independent_views():
    front = _hits("left_pillar", range(10))
    side = _hits("left_repeater", range(5, 15), z=-5.0)
    rear = _hits("back", range(10, 20), z=-10.0)
    joined = list(tracking._long_trucks([front, side, rear]))
    assert len(joined) == 1 and joined[0][2] == 4
    assert len(joined[0][1]) == 30
    for other in (
        _hits("left_pillar", range(10)),
        _hits("back", range(10), x=8.0),
        _hits("back", range(10), bright=120.0),
    ):
        assert len(list(tracking._long_trucks([front, other]))) == 2


def test_cropped_mask_inside_truck_is_not_a_second_vehicle():
    rig = lenses()
    centre = flat(-4.0, 2.0)
    n = 20
    obs = [_observe(i, "left_pillar", rig["left_pillar"], outline(3) * PRIOR[3] + centre) for i in range(n)]
    main = tracking.Track(0, 3, PRIOR[3], 0, np.tile(centre, (n, 1)), np.zeros(n), np.ones(n), obs)
    # A duplicate was classified as a smaller van, but the mask is already explained.
    part = replace(main, uid=1, kind=5, size=PRIOR[5], observations=obs[::2])
    assert len(tracking._distinct([main, part], rig, 30.0)) == 1
    # A different appearance or disjoint projection must retain both.
    blue = [replace(o, color=np.full((3, 3), [190.0, 60.0, 20.0])) for o in part.observations]
    assert len(tracking._distinct([main, replace(part, observations=blue)], rig, 30.0)) == 2
    assert not tracking._fragment_coverage(replace(main, centres=-main.centres), obs, rig)


def _rear_pair(uid, rig, lag):
    n = 48
    first = uid * 60
    centres = flat(4.0, -7.0 - np.arange(n) * 0.37)
    body = outline(2) * PRIOR[2]
    side = [_observe(i + first, "right_repeater", rig["right_repeater"], body + centres[i]) for i in range(n)]
    main = tracking.Track(uid * 2, 2, PRIOR[2], first, centres, np.zeros(n), np.ones(n), side)
    back = [_observe(i + first, "back", rig["back"], body + centres[i - lag]) for i in range(12, 40, 2)]
    part = tracking.Track(
        uid * 2 + 1, 0, PRIOR[0], first + 12, centres[12 - lag : 40 - lag], np.zeros(28), np.ones(28), back
    )
    return main, part


def test_rear_duplicates_require_independent_agreement_and_preserve_frame_indices():
    rig = lenses()
    pairs = [track for i in range(3) for track in _rear_pair(i, rig, 8)]
    assert len(tracking._distinct(pairs[:4], rig, 30.0)) == 4
    original = [o.index for tr in pairs for o in tr.observations]
    result = tracking._distinct(pairs, rig, 30.0)
    assert [t.uid for t in result] == [0, 2, 4]
    assert original == [o.index for tr in pairs for o in tr.observations]
    assert len(tracking._distinct([*pairs, *_rear_pair(3, rig, 0)], rig, 30.0)) == 5


def test_rear_conflict_preserves_compatible_simultaneous_detections():
    rig = lenses()
    witnesses = [track for i in range(3) for track in _rear_pair(i, rig, 8)]
    main, part = _rear_pair(4, rig, 8)
    _, accurate = _rear_pair(4, rig, 0)
    # Compatible same-frame evidence means another car is visible.
    together = replace(main, observations=main.observations + accurate.observations)
    kept = tracking._distinct([*witnesses, together, part], rig, 30.0)
    assert [t.uid for t in kept] == [0, 2, 4, 8, 9]
    # A previous track incorrectly linked to this car has a disjoint projection.
    wrong = [replace(o, box=o.box + np.array([-180, 0, -180, 0])) for o in accurate.observations]
    contaminated = replace(main, observations=main.observations + wrong)
    kept = tracking._distinct([*witnesses, contaminated, part], rig, 30.0)
    assert [t.uid for t in kept] == [0, 2, 4, 8]
    assert all(o.camera != "back" for o in kept[-1].observations)
    assert len(contaminated.observations) == len(main.observations) + len(wrong)


def test_stopped_interval_inside_moving_track_allows_departure():
    truth = np.tile([7.0, 17.0, 1.71], (45, 1))
    truth[:8, 0] -= np.linspace(1.0, 0.1, 8)
    truth[-8:, 0] += np.linspace(0.1, 1.0, 8)
    rig, hits, motion, rec = _measure(truth)
    ev = fit.Evidence(hits, 2, rig, motion)
    noisy = truth.copy()
    noisy[8:-8, 0] += np.linspace(-0.04, 0.04, len(noisy) - 16)
    noisy[8:-8, 2] += np.linspace(-0.006, 0.006, len(noisy) - 16)
    result = fit._rest_intervals(ev, noisy, PRIOR[2], rec.time, np.arange(len(hits)))
    np.testing.assert_allclose(result[15:-15], truth[15:-15], atol=1.0e-10)
    np.testing.assert_allclose(result[:8], truth[:8])
    np.testing.assert_allclose(result[-8:], truth[-8:])


def test_crawl_is_not_held_at_median_position():
    truth = np.tile([7.0, 17.0, 1.71], (40, 1))
    truth[:, 0] += np.linspace(0, 0.35, len(truth))
    rig, hits, motion, rec = _measure(truth)
    ev = fit.Evidence(hits, 2, rig, motion)
    result = fit._rest_intervals(ev, truth, PRIOR[2], rec.time, np.arange(len(hits)))
    np.testing.assert_array_equal(result, truth)


@pytest.mark.parametrize("side", [-1, 1])
def test_consistent_tire_contacts_correct_side_pass_scale(side):
    n = 72
    z = np.linspace(-7.0, 6.0, n)
    time = np.linspace(0, 3, n)
    truth = flat(3.90 * side, z)
    initial = flat(4.40 * side, z)
    motion = Motion(np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(4), {})
    prefix = "left" if side < 0 else "right"
    rig = lenses()
    observations = []
    for i, centre in enumerate(truth):
        camera = prefix + ("_repeater" if z[i] < -0.8 else "_pillar")
        observations.append(_observe(i, camera, rig[camera], centre + outline(1) * PRIOR[1]))
    a = tracking.Track(0, 1, PRIOR[1], 0, initial.copy(), np.zeros(n), np.ones(n), observations)
    rec = SimpleNamespace(time=time)
    single = replace(a, observations=observations[:20], centres=initial.copy())
    tracking._lateral(single, rig, motion, rec)
    np.testing.assert_array_equal(single.centres, initial)
    tracking._lateral(a, rig, motion, rec)
    np.testing.assert_allclose(a.centres[:, 0], truth[:, 0], atol=0.18)
    np.testing.assert_array_equal(a.centres[:, 2], truth[:, 2])
