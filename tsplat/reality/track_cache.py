"""Resume a complete multi-camera solve when only the scenery or player changed."""

from __future__ import annotations

import hashlib
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import crossings, detect, fit, geometry, reconstruct, shape, tracking, transitions


def key(rec, motion, observations, span):
    digest = hashlib.sha256(b"rigid-tracks-v1")
    for module in (detect, fit, geometry, shape, tracking, transitions):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(repr((span, rec.fps)).encode())
    for data in (rec.time, motion.speed, motion.angle):
        digest.update(data.tobytes())
    for item in observations:
        digest.update(repr((int(item.label), float(item.score))).encode())
        digest.update(item.color.tobytes())
    return reconstruct._inputs(digest, rec, motion, observations)


def save(path, tracks, observations):
    """Use indices into this recording's verified observations. Never unpickle cache data."""
    lookup = {id(o): i for i, o in enumerate(observations)}
    rows, sizes, poses, evidence = [], [], [], []
    for track in tracks:
        poses.append(np.column_stack([track.centres, track.angles, track.opacity]))
        sizes.append(track.size)
        evidence.extend(lookup[id(o)] for o in track.observations)
        rows.append((track.uid, track.kind, track.first, track.stop, len(evidence), track.roof_only))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        np.savez(
            staged,
            key=path.stem,
            table=np.asarray(rows, dtype=np.int64).reshape(-1, 6),
            dimensions=np.asarray(sizes, dtype=np.float64).reshape(-1, 3),
            poses=np.concatenate(poses) if poses else np.empty((0, 5)),
            evidence=np.asarray(evidence, dtype=np.int64),
        )
        staged.replace(path)


def load(path, observations, span):
    try:
        with np.load(path, allow_pickle=False) as data:
            if data["key"].item() != path.stem:
                return None
            table, sizes, poses, ids = (data[k] for k in ("table", "dimensions", "poses", "evidence"))
        if (
            table.ndim != 2
            or table.shape[1] != 6
            or table.dtype.kind != "i"
            or sizes.shape != (len(table), 3)
            or poses.ndim != 2
            or poses.shape[1] != 5
            or ids.ndim != 1
            or ids.dtype.kind != "i"
            or np.any((ids < 0) | (ids >= len(observations)))
            or not np.isfinite(poses).all()
            or not np.all((sizes > 0) & np.isfinite(sizes))
            or len(np.unique(table[:, 0])) != len(table)
        ):
            return None
        tracks = []
        offset = used = 0
        for row, size in zip(table.tolist(), sizes, strict=True):
            uid, kind, first, stop, end, roof = row
            if not (
                0 <= kind < len(shape.PRIOR) and span.start <= first < stop <= span.stop and used <= end <= len(ids)
            ):
                return None
            hits = [observations[i] for i in ids[used:end]]
            if any(not first <= o.index < stop for o in hits):
                return None
            a = poses[offset : offset + stop - first]
            tracks.append(tracking.Track(uid, kind, size, first, a[:, :3], a[:, 3], a[:, 4], hits, bool(roof)))
            offset += stop - first
            used = end
        return tracks if offset == len(poses) and used == len(ids) else None
    except (OSError, EOFError, ValueError, TypeError, IndexError, KeyError, zipfile.BadZipFile):
        return None


def solve(rec, motion, observations, span, cache):
    path = cache / "tracks" / (key(rec, motion, observations, span) + ".npz")
    # Keep the original metric solve reusable while the occlusion-aware
    # fit changes. Both layers depend on the exact same measured masks.
    digest = hashlib.sha256(path.stem.encode())
    digest.update(Path(crossings.__file__).read_bytes())
    final = cache / "crossings" / (digest.hexdigest() + ".npz")
    tracks = load(path, observations, span) if path.is_file() else None
    if tracks is None:
        tracks = tracking.solve(rec, motion, observations, span, world=True)
        save(path, tracks, observations)
    elif final.is_file() and (found := load(final, observations, span)) is not None:
        return found
    refined = crossings.recover(rec, motion, geometry.lenses(motion.align), observations, tracks)
    save(final, refined, observations)
    return refined
