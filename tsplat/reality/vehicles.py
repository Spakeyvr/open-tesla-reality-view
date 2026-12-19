"""Pack rigid vehicle assets and world transforms for the Three.js player.

Coordinates are metres, X right, Y up, forward along -Z. All binary values
are little endian. Each track stores contiguous rows of (position XYZ,
quaternion XYZW, wheel angle, visibility), vertices (XYZ, normal, UV), and
unsigned 16-bit triangle indices. Byte offsets point to 4-byte boundaries.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import texture
from .geometry import lenses, yaw
from .surface_mesh import build
from .terrain import _Road
from .tracking import fade


class _Contacts:
    """Intersect the four wheels with the persistent road used by the viewer."""

    def __init__(self, motion, first, stop, fps, relief=None):
        self.relief = relief
        self.road = _Road(motion, first, stop, fps)
        distance = self.road.distance
        self.s = np.arange(distance[0] - 100, distance[-1] + 101, 0.5)
        cross = self.road.points(self.s, np.array([0.0, 1.0]))
        self.centre = cross[:, 0]
        self.right = cross[:, 1] - cross[:, 0]
        self.tree = cKDTree(self.centre[:, [0, 2]])

    def _height(self, xyz, hint):
        _, k = self.tree.query(xyz[:, [0, 2]])
        # A nearby flyover or a later return to the same street can be
        # closer in XZ. Restrict the search to this portion of the drive.
        wrong = np.flatnonzero(abs(self.s[k] - hint) > 120)
        for i in wrong:
            near = np.searchsorted(self.s, hint[i] + np.array([-110, 110]))
            local = self.centre[near[0] : near[1], :][:, [0, 2]]
            k[i] = near[0] + np.argmin(np.sum((local - xyz[i, [0, 2]]) ** 2, axis=1))
        # Find the two neighbouring cross sections bracketing the wheel
        # and interpolate the surface height between them.
        lo = np.maximum(k - 1, 0)
        hi = np.minimum(k + 1, len(self.s) - 1)

        def cross(j):
            c, r = self.centre[j], self.right[j]
            dx, dz = xyz[:, 0] - c[:, 0], xyz[:, 2] - c[:, 2]
            lateral = dx * r[:, 0] + dz * r[:, 2]
            elevation = c[:, 1] + np.clip(lateral, -24, 24) * r[:, 1]
            if self.relief is not None:
                elevation += self.relief(self.road.first, self.s[j], lateral)
            return dz * r[:, 0] - dx * r[:, 2], elevation

        a, h0 = cross(lo)
        b, h1 = cross(hi)
        t = np.divide(a, a - b, out=np.full_like(a, 0.5), where=abs(a - b) > 1.0e-5)
        return h0 + np.clip(t, 0, 1) * (h1 - h0)

    def pose(self, track, mesh):
        motion = self.road.motion
        span = slice(track.first, track.stop)
        heading = motion.angle[span] + track.angles
        xyz = motion.pos[span] + yaw(track.centres, motion.angle[span])
        x = mesh.half_width * 0.87
        rear, front = mesh.axles
        footprint = np.array([[-x, 0, rear], [x, 0, rear], [-x, 0, front], [x, 0, front]])
        wheel = xyz[:, None] + yaw(footprint[None], heading[:, None])
        heights = self._height(wheel.reshape(-1, 3), np.repeat(motion.distance[span], 4)).reshape(-1, 4)
        # Least-squares plane through the four tire contacts. Do not copy
        # the camera's suspension movement onto another vehicle.
        slope = (heights[:, 2:].mean(axis=1) - heights[:, :2].mean(axis=1)) / (front - rear)
        bank = (heights[:, 1::2] - heights[:, ::2]).mean(axis=1) / (2 * x)
        xyz[:, 1] = heights.mean(axis=1) - slope * (front + rear) * 0.5
        angles = np.column_stack((heading, -np.arctan(slope), np.arctan(bank)))
        return xyz, Rotation.from_euler("YXZ", angles).as_matrix()


def _poses(track, rec, motion, radius, contact=None):
    span = slice(track.first, track.stop)
    basis = getattr(motion, "basis", None)
    if contact is not None:
        world, rotation = contact
    else:
        axes = Rotation.from_euler("y", motion.angle[span, None]).as_matrix() if basis is None else basis[span]
        world = motion.pos[span] + np.einsum("nij,nj->ni", axes, track.centres)
        rotation = axes @ Rotation.from_euler("y", track.angles[:, None]).as_matrix()

    # Signed travel along the rolling direction works in reverse and on slopes.
    heading = rotation[:, :, 2]
    tangent = (heading[:-1] + heading[1:]) * 0.5
    ds = np.einsum("ij,ij->i", np.diff(world, axis=0), tangent)
    if len(ds) > 2:
        ds = gaussian_filter1d(ds, 1.3, mode="nearest")
    phase = np.r_[0, np.cumsum(ds / radius)]

    # Range fades belong to the chase camera. A free camera may look behind
    # the rig, so fade only where evidence begins or ends within the recording.
    time = rec.time[span]
    visibility = np.ones(len(time))
    if track.first and not rec.cut[track.first]:
        visibility *= fade((time - time[0] + 0.02) / 0.33)
    if track.stop < len(rec.time) and not rec.cut[track.stop]:
        visibility *= fade((time[-1] - time + 0.02) / 0.33)

    # Reflect both the local and the world axes to get a proper rotation.
    sign = np.array([1.0, 1.0, -1.0])
    quat = Rotation.from_matrix(rotation * sign * sign[:, None]).as_quat()
    rows = np.column_stack((world * sign, quat, phase, visibility))
    if not np.isfinite(rows).all():
        raise ValueError(f"non-finite vehicle pose for track {track.uid}")
    return rows.astype("<f4")


def _geometry(mesh):
    sign = np.float32([1, 1, -1])
    uv = (mesh.uv + 0.5) / mesh.atlas_size
    # Negative U flags the axle's rotating vertices. Recover U with abs()
    # before sampling the texture. UVs otherwise lie strictly inside (0,1).
    x, y, d, _ = mesh.charts["wheel"]
    wheel = (mesh.uv[:, 1] >= y) & (mesh.uv[:, 0] < x + d)
    uv[wheel, 0] *= -1
    vertices = np.column_stack((mesh.xyz * sign, mesh.normal * sign, uv))
    if len(vertices) > 65535 or not np.isfinite(vertices).all():
        raise ValueError("invalid traffic mesh")
    # Reflecting Z reverses triangle winding.
    return vertices.astype("<f4"), mesh.faces[:, ::-1].astype("<u2")


def write(folder: Path, rec, motion, tracks, span: range, cache: Path, *, relief=None, cancel=None) -> dict:
    """Export only tracks intersecting the requested presentation interval."""
    if span.step != 1 or span.start < 0 or span.stop > len(rec.time):
        raise ValueError("vehicle export requires a contiguous frame interval in the recording")
    active = [t for t in tracks if max(t.first, span.start) < min(t.stop, span.stop)]
    if not active:
        return {"tracks": []}
    root = folder / "vehicles"
    root.mkdir(exist_ok=True, parents=True)
    options = dict(cancel=cancel) if cancel is not None else {}
    paths = texture.prepare(rec, active, lenses(motion.align), cache, **options)
    entries = []
    roads = {}
    if getattr(motion, "distance", None) is not None and hasattr(rec, "groups"):
        for first, end in rec.groups():
            if first < span.stop and end > span.start:
                roads[int(first)] = _Contacts(motion, first, end, float(rec.fps), relief)
    binary = root / "tracks.bin"
    with binary.open("wb") as target:
        for track in active:
            if cancel is not None and cancel.is_set():
                raise KeyboardInterrupt
            source, res = paths[track.uid]
            mesh = build(track.kind, track.size, res)
            atlas = root / f"{track.uid}.png"
            shutil.copyfile(source, atlas)
            first = max(track.first, span.start)
            stop = min(track.stop, span.stop)
            road = next((v for a, v in roads.items() if a <= first < v.road.end), None)
            contact = road.pose(track, mesh) if road else None
            poses = _poses(track, rec, motion, mesh.radius, contact)[first - track.first : stop - track.first]
            vertices, indices = _geometry(mesh)
            entries.append(
                {
                    "id": int(track.uid),
                    "kind": int(track.kind),
                    "first": int(first - span.start),
                    "count": len(poses),
                    "offset": target.tell(),
                    "vertices": len(vertices),
                    "indices": int(indices.size),
                    "atlas": atlas.relative_to(folder).as_posix(),
                    "size": track.size.tolist(),
                    "axles": (-mesh.axles).tolist(),
                    "radius": float(mesh.radius),
                }
            )
            for rows in (poses, vertices, indices):
                target.write(rows.tobytes())
            target.write(bytes(-target.tell() % 4))
    return {"file": binary.relative_to(folder).as_posix(), "tracks": entries}
