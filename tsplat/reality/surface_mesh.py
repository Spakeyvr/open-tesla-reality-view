"""Metric traffic geometry. Each body patch has its own non-overlapping UV chart."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .shape import SECTIONS


@dataclass
class Mesh:
    xyz: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    body_faces: int
    charts: dict
    atlas_size: tuple[int, int]
    axles: np.ndarray
    radius: float
    half_width: float


def _unit(a):
    return a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))


def _grid(n, m):
    i = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    return np.concatenate([i[:, None] + [0, 1, m], i[:, None] + [m, 1, m + 1]])


def build(kind, size, resolution=512):
    """Sweep a filleted shell through fitted stations. Length runs from hatch to nose."""
    width, height, length = size
    radius = min(width * (0.18, 0.19, 0.199, 0.204, 0.19, 0.187)[kind], height * 0.233, length * 0.09)
    hubs = np.array(((0.202, 0.81), (0.198, 0.806), (0.195, 0.813), (0.188, 0.87), (0.21, 0.815), (0.187, 0.826))[kind])
    width_px = max(96, int(resolution))
    side_px = max(36, round(width_px * height / length * 1.14))
    cap_px = min(width_px // 2 - 6, round(width_px * width / length * 1.13))
    top_px = max(32, round(width_px * width / length))
    wheel_px = min(width_px // 2, max(32, round(width_px * radius * 2.35 / length)))
    charts = {}
    row = 2
    for name, h in (("left", side_px), ("right", side_px), ("top", top_px)):
        charts[name] = (2, row, width_px, h)
        row += h + 4
    charts["rear"] = (2, row, cap_px, side_px)
    charts["front"] = (cap_px + 6, row, cap_px, side_px)
    row += side_px + 4
    charts["wheel"] = (2, row, wheel_px, wheel_px)
    charts["trim"] = (wheel_px + 6, row, 24, 24)
    atlas_size = (width_px + 4, row + wheel_px + 2)
    vertices = []
    faces = []
    start = 0

    def patch(x, y, z, chart, u, v, direction):
        nonlocal start
        p = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
        n = _unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))) * direction
        i, j, w, h = charts[chart]
        tex = np.stack(np.broadcast_arrays(i + u * (w - 1), j + v * (h - 1), p[..., 0]), axis=-1)[..., :2]
        f = _grid(*p.shape[:2]) + start
        faces.append(f if direction > 0 else f[:, ::-1])
        start += p.shape[0] * p.shape[1]
        vertices.append(np.concatenate([p, n, tex], axis=-1).reshape(-1, 8))

    # Additional stations around the wheel openings prevent clipped circular arches.
    steps = 14 if resolution >= 288 else 8
    arch_z = (radius * 1.085 / length) * np.sin(np.linspace(-np.pi / 2, np.pi / 2, steps + 1))
    knots = np.array(SECTIONS[kind])
    stations = np.concatenate([np.linspace(0, 1, steps * 3 + 1), knots[:, 0], *(a + arch_z for a in hubs)])
    if kind == 2:
        # Retain sharp returns at the ends of the bed and a rolled edge at
        # the cab even when the camera saw the vehicle only from the front.
        stations = np.r_[stations, 0.023, 0.026, 0.034, 0.04, 0.323, 0.332, 0.341, 0.35, 0.366, 0.375, 0.388]
    f = np.unique(stations.round(6))
    f = f[(f >= 0) & (f <= 1)]
    profile = PchipInterpolator(knots[:, 0], knots[:, 1:])
    belt, shoulder, roof, crown = profile(f).T
    # The box and cab meet at a vertical bulkhead. Preserve the step in height.
    belt *= width / 2
    roof *= width / 2
    shoulder *= height
    crown *= height
    dz = np.min(abs(f[:, None] - hubs), axis=1) * length
    opening = radius * 1.085
    skirt = (
        0.122 * height
        + 0.066 * height * np.exp(-((f / 0.095) ** 2))
        + 0.026 * height * np.exp(-(((f - 1) / 0.065) ** 2))
    )
    if kind == 3:
        skirt = np.where(f < 0.715, height * 0.245, height * 0.106)
    arch = np.sqrt(np.maximum(0, opening**2 - dz**2))
    floor = np.maximum(skirt, np.where(dz < opening, radius + arch, 0))
    floor = np.minimum(floor, shoulder - 0.034)
    shoulder = np.minimum(shoulder, crown - 0.014)
    flare = 0.013 * np.exp(-np.square(dz / (opening * 1.1))) if kind != 3 else 0
    z = (f - 0.5) * length
    # Lower sill, crease, shoulder, canted glass, rain gutter.
    shoulder_round = np.minimum(0.037, (crown - shoulder) * 0.23)
    y = np.array(
        [
            floor,
            floor + 0.12 * (shoulder - floor),
            floor + 0.47 * (shoulder - floor),
            floor + 0.81 * (shoulder - floor),
            shoulder,
            shoulder + shoulder_round,
            shoulder + 0.5 * (crown - shoulder),
            crown - shoulder_round,
            crown - 0.021 * height,
        ]
    )
    y[-1] = np.maximum(y[-2] + 0.002, y[-1])
    y[-1] = np.minimum(crown - 0.004, y[-1])
    x = np.array(
        [
            belt * 0.956 + flare,
            belt * 0.982 + flare,
            belt * 0.997 + flare,
            belt,
            belt * 0.993,
            belt * 0.963 + roof * 0.02,
            belt * 0.49 + roof * 0.51,
            roof + 0.020,
            roof,
        ]
    )
    if kind == 3:
        x[:-2, f < 0.715] = width * 0.5
    for side, name in ((-1, "left"), (1, "right")):
        patch(x * side, y, z, name, f, 1 - y / height, -side)

    cross = np.array([-1, -0.971, -0.90, -0.76, -0.55, -0.29, 0, 0.29, 0.55, 0.76, 0.9, 0.971, 1])[:, None]
    if kind == 2:
        profile_x = [0.09, 0.18, 0.27, 0.36, 0.45, 0.54, 0.64, 0.74, 0.82, 0.865, 0.885, 0.915, 0.945, 0.974, 1]
        cross = np.array([-v for v in reversed(profile_x)] + [0.0] + profile_x)[:, None]
    drop = 0.42 * cross**2 + 0.58 * cross**12
    top = crown - drop * (crown - y[-1])
    if kind == 3:
        # Straight cargo roof and rolled top rails meet at a small-radius fillet.
        top[:, f < 0.715] = (crown - (abs(cross) ** 16) * (crown - y[-1]))[:, f < 0.715]
    if kind == 2:
        # A recessed, ribbed floor, vertical inner walls and narrow rail caps.
        ends = np.clip(np.minimum(f - 0.026, 0.341 - f) * 110, 0, 1)
        recess = ends * np.clip((0.916 - abs(cross)) / 0.047, 0, 1)
        floor_detail = 0.0045 * np.cos(cross * np.pi / 0.09)
        top = top - recess * (0.198 * height - floor_detail)
        top += 0.011 * ends * np.exp(-(((abs(cross) - 0.95) / 0.027) ** 2))
        # Shallow, rounded stampings give the cab roof specular ridges.
        crown_detail = np.clip(np.minimum(f - 0.378, 0.625 - f) * 27, 0, 1)
        top -= 0.008 * crown_detail * (abs(cross) < 0.72) * (0.5 - 0.5 * np.cos(cross * np.pi / 0.18))
    # Arc length gives steep hatch glass sufficient texture resolution.
    s = np.r_[0, np.cumsum(np.hypot(np.diff(z), np.diff(crown)))]
    patch(cross * roof, top, z, "top", s / s[-1], cross * 0.5 + 0.5, 1)

    for k, name, sign in ((0, "rear", -1), (-1, "front", 1)):
        capx = np.vstack((x[:, k, None] * cross.T, roof[k] * cross.T))
        capy = np.vstack((np.broadcast_to(y[:, k, None], capx[:-1].shape), top[:, k]))
        patch(capx, capy, z[k], name, capx / width + 0.5, 1 - capy / height, sign)

    body_faces = sum(map(len, faces))

    # A recessed dark well occupies the area behind each cut-out. The undertray
    # closes the bottom of the shell when viewed at grazing angles.
    bottom = np.minimum(floor, skirt)
    for side in (-1, 1):
        inside = np.stack([x[0] * 0.69, x[0]]) * side
        patch(inside, np.stack([bottom, floor]), z, "trim", 0.08, 0.5, -side)
    patch(np.array([[-1], [1]]) * x[0] * 0.69, bottom, z, "trim", 0.08, 0.5, -1)

    def extrusion(cx, cy, cz, sx, sy, sz, tone):
        # Box-section underbody members and perimeter mouldings.
        a, b, c = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij"))
        block = np.stack([cx + 0.5 * sx * a, cy + 0.5 * sy * b, cz + 0.5 * sz * c], axis=-1)
        for axis in range(3):
            for plane in range(2):
                coords = np.take(block, plane, axis=axis)
                outward = (1 - 2 * plane) * (-1 if axis == 1 else 1)
                patch(*np.moveaxis(coords, -1, 0), "trim", tone, 0.45 + 0.25 * b.take(plane, axis=axis), outward)

    if kind == 3:
        # Underride step, its brackets and the recessed frame supporting the floor.
        extrusion(0, height * 0.196, -0.27 * length, 0.70 * width, 0.126 * height, 0.43 * length, 0.12)
        extrusion(0, height * 0.146, -0.488 * length, 0.91 * width, 0.036 * height, 0.032 * length, 0.40)
        extrusion(0, height * 0.166, -0.488 * length, 0.916 * width, 0.009 * height, 0.034 * length, 0.12)

        # Roll-formed roof capping. Both lips meet the sheet, with a bright
        # radius above the panel and a short return that shades the joint.
        lip = np.array([-0.008, 0.007, 0.015, 0.013, 0.003, -0.018, -0.066, -0.075, -0.075])[:, None]
        level = height + np.array([-0.081, -0.081, -0.065, -0.028, -0.008, 0.009, 0.012, 0.007, -0.009])[:, None]
        finish = np.array([0.13, 0.19, 0.53, 0.68, 0.85, 0.96, 0.89, 0.54, 0.24])[:, None]
        half = width * 0.50
        for sign, edge in ((-1, -0.50), (1, 0.706 - 0.50)):
            patch(np.array([-half, half]), level, edge * length + sign * lip, "trim", 0.40, finish, sign)

        for side in (-1, 1):
            patch(side * (half + lip), level, np.array([-0.50, 0.206]) * length, "trim", 0.40, finish, -side)
            for edge in (-0.494, 0.201):
                extrusion(side * (half + 0.003), 0.609 * height, edge * length, 0.028, 0.724 * height, 0.070, 0.40)
            extrusion(
                side * width * 0.313,
                height * 0.195,
                -0.482 * length,
                0.046 * width,
                0.107 * height,
                0.023 * length,
                0.40,
            )
            extrusion(
                side * width * 0.397,
                height * 0.155,
                (hubs[0] - 0.5) * length - radius - 0.09,
                0.192 * width,
                0.226 * height,
                0.025,
                0.13,
            )

            # Commercial mirrors sit outboard of the box so the driver sees
            # around it. The tall dark housing has two arms and inset glass.
            mx, my, mz = side * (half + 0.115), 0.535 * height, 0.292 * length
            for dy in (-0.11, 0.073):
                extrusion(side * (half - 0.082), my + dy, mz, 0.417, 0.031, 0.048, 0.12)
            theta = np.linspace(0, 2 * np.pi, 25)[None, :]
            circle = np.array([np.cos(theta), np.sin(theta)])
            ex, ey = np.sign(circle) * abs(circle) ** 0.44
            scale = np.array([0.033, 0.81, 0.87, 0.96, 1, 0.97, 0.72, 0.01])[:, None]
            depth = np.array([-0.069, -0.069, -0.078, -0.075, -0.053, 0.043, 0.073, 0.080])[:, None]
            glass = np.arange(len(scale))[:, None] < 2
            patch(
                mx + 0.097 * ex * scale,
                my + 0.179 * ey * scale,
                mz + depth,
                "trim",
                np.where(glass, 0.40, 0.12),
                0.37 + 0.24 * ey * scale,
                1,
            )
    if kind == 1:
        for side in (-1, 1):
            # Flush roof rails follow the rise and fall of the roof panel.
            rail = np.linspace(0.13, 0.60, 14)
            _, _, rx, ry = profile(rail).T
            patch(
                side * (width * rx * 0.439 + np.array([[-0.021], [-0.016], [0.016], [0.021]])),
                height * ry + np.array([[-0.018], [0.019], [0.019], [-0.018]]),
                length * (rail - 0.5),
                "trim",
                0.41,
                np.array([[0.2], [0.4], [0.88], [0.3]]),
                side,
            )

    # Lathed tires with sidewall bulge, shoulder, tread, bead, lip and hub.
    phi = np.linspace(0, 2 * np.pi, 36 if resolution >= 288 else 20)[None, :]
    ring = np.array([0.008, 0.21, 0.53, 0.626, 0.655, 0.705, 0.823, 0.942, 0.993, 1, 1, 0.958, 0.78, 0.01])[:, None]
    offset = np.array([0.018, 0.021, 0.032, 0.006, 0.003, 0.012, 0.005, 0.033, 0.074, 0.11, 0.203, 0.225, 0.23, 0.23])[
        :, None
    ]
    for side in (-1, 1):
        for hub in hubs:
            xc = side * (profile(hub)[0] * width / 2 - offset * width * 0.50)
            yc = radius * (1 + ring * np.sin(phi))
            zc = length * (hub - 0.5) + radius * ring * np.cos(phi)
            patch(xc, yc, zc, "wheel", 0.5 + 0.499 * ring * np.cos(phi), 0.5 + 0.499 * ring * np.sin(phi), side)
            if kind == 3 and hub == hubs[0]:
                # Paired rear tires carry the cargo frame. Keep the recessed
                # inner carcass dark rather than duplicating a second hubcap.
                patch(xc - side * 0.114 * width, yc, zc, "trim", 0.11, 0.5, side)
        if kind == 3:
            continue
        # Aerodynamic door mirrors on a stalk just ahead of the side glass.
        anchor = (0.697, 0.677, 0.697, 0.838, 0.925, 0.785)[kind]
        b, bh, _, _ = profile(anchor)
        theta = np.linspace(-1.54, 1.54, 8)[:, None]
        for dx, dy, rz, tone in ((0.002, 0.012, 0.051, 0.16), (0.128, 0.067, 0.088, 0.7)):
            patch(
                side * (b * width * 0.48 + dx + 0.125 * np.cos(theta) * np.cos(phi)),
                bh * height + dy + 0.066 * np.sin(theta),
                length * (anchor - 0.5) + rz * np.cos(theta) * np.sin(phi),
                "trim",
                tone,
                0.5 + 0.48 * np.sin(theta),
                -side,
            )
    packed = np.concatenate(vertices).astype(np.float32)
    return Mesh(
        *(np.ascontiguousarray(packed[:, s]) for s in (slice(3), slice(3, 6), slice(6, 8))),
        np.concatenate(faces).astype(np.int32),
        body_faces,
        charts,
        atlas_size,
        (hubs - 0.5) * length,
        radius,
        width / 2,
    )
