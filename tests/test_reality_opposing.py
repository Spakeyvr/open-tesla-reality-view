"""Cross-camera approaching traffic on a separated carriageway."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import tracking
from tsplat.reality.detect import Observation
from tsplat.reality.geometry import flat, lenses, yaw
from tsplat.reality.motion import Motion
from tsplat.reality.shape import PRIOR, outline


def _pass(x=-18.0, speed=22.0):
    fps = 36
    travel = 24.0
    seconds = np.arange(0, 170 / (travel + speed), 1.0 / fps)
    n = len(seconds)
    rec = SimpleNamespace(time=seconds, cut=np.zeros(n, bool), fps=fps)
    rig = lenses()
    heading = 1.23
    pos = yaw(flat(0, seconds * travel), heading)
    motion = Motion(pos, np.full(n, heading), np.full(n, travel), seconds * travel, np.zeros(4), {})
    shape = (1024, 663)
    truth = flat(x, 155 - (travel + speed) * seconds)
    cloud = yaw(outline(0) * PRIOR[0], np.pi)
    observations = []
    for i in range(0, n, 3):
        for camera in ("front", "left_pillar" if x < 0 else "right_pillar"):
            uv = rig[camera].project(cloud + truth[i], shape, extend=True)
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            if np.any(lo < 0) or np.any(hi > shape):
                continue
            # A change in the apparent road grade should not cause the
            # far vehicle to dart towards or away from the sensor.
            box = np.r_[lo, hi]
            box[1::2] += 9 * np.sin(seconds[i])
            observations.append(Observation(i, camera, 2, 0.90, box, shape, np.full((3, 3), 120.0), b""))
    return rec, motion, observations, rig, truth


@pytest.mark.parametrize("x", (-18.0, 20.0))
def test_independent_approach_has_one_metric_path(x):
    rec, motion, obs, rig, truth = _pass(x)
    (track,) = tracking._opposing(rec, motion, obs, rig, [])
    assert track.centres[0, 2] > 120
    assert track.centres[-1, 2] < 5
    assert np.all(np.cos(track.angles) < -0.99)
    assert np.max(abs(track.centres[:, 0] - x)) < 1
    assert np.max(abs(track.centres[:, 2] - truth[track.first : track.stop, 2])) < 6
    assert set(o.camera for o in track.observations) == set(o.camera for o in obs)


def test_refuse_single_camera_cut_or_stationary():
    rec, motion, obs, rig, _ = _pass()
    assert not tracking._opposing(rec, motion, [o for o in obs if o.camera == "front"], rig, [])
    rec.cut[min(o.index for o in obs if o.camera != "front")] = True
    assert not tracking._opposing(rec, motion, obs, rig, [])
    rec, motion, obs, rig, _ = _pass(speed=0.0)
    assert not tracking._opposing(rec, motion, obs, rig, [])


def test_merge_disconnected_ends_keep_close_tracks_and_reject_duplicate():
    rec, motion, obs, rig, _ = _pass()
    (path,) = tracking._opposing(rec, motion, obs, rig, [])
    front = [o for o in path.observations if o.camera == "front"][-10:]
    side = [o for o in path.observations if o.camera != "front"]

    def part(uid, group):
        first, stop = group[0].index, group[-1].index + 1
        span = slice(first - path.first, stop - path.first)
        return replace(
            path,
            uid=uid,
            first=first,
            centres=path.centres[span],
            angles=path.angles[span],
            opacity=path.opacity[span],
            observations=group,
        )

    a, b = part(1, front), part(2, side)
    (joined,) = tracking._opposing(rec, motion, obs, rig, [a, b])
    assert joined.first < a.first and joined.stop == b.stop
    assert joined.uid == a.uid
    nearby = replace(a, centres=a.centres + [14, 0, 0])
    (fixed,) = tracking._opposing(rec, motion, obs, rig, [nearby])
    assert fixed is nearby
    other = replace(path, uid=42, observations=[])
    (unique,) = tracking._opposing(rec, motion, obs, rig, [other])
    assert unique is other
