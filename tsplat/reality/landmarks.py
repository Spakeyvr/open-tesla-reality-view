"""Metric, coloured landmarks from repeated views of the same static features."""

from __future__ import annotations

import numpy as np


def triangulate(first, second, a, b):
    """Least distance between measured rays, in the local scene coordinate system."""
    x = first.lens.rays(a) @ first.axis.T
    y = second.lens.rays(b) @ second.axis.T
    d = second.centre - first.centre
    normal = np.cross(x, y)
    denom = np.maximum(1e-14, np.sum(normal**2, axis=1))
    u = np.sum(np.cross(d, y) * normal, axis=1) / denom
    v = np.sum(np.cross(d, x) * normal, axis=1) / denom
    p = first.centre + x * u[:, None]
    q = second.centre + y * v[:, None]
    error = np.linalg.norm(p - q, axis=1) * first.lens.focal / np.maximum(0.01, np.minimum(u, v))
    ok = (u > 2.0) & (v > 2.0) & (np.maximum(u, v) < 200) & (denom > 0.00006) & (error < 1.6)
    return 0.5 * (p + q), ok


def tracks(root, views):
    """Track in both directions. An image is never a scene surface."""
    import cv2

    def load(shot):
        rgb = cv2.imread(str(root / "images" / shot.filename))
        keep = cv2.imread(str(root / "images" / "masks" / (shot.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        return rgb, cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), keep

    previous = None
    for target in views:
        current = load(target)
        if previous is not None:
            first, (bgr, a, valid) = previous
            _, b, accept = current
            p = cv2.goodFeaturesToTrack(a, 1800, 0.0015, 6, mask=valid, blockSize=4)
            if p is not None:
                opts = dict(winSize=(17, 17), maxLevel=4)
                q, keep, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opts)
                r, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opts)
                reliable = (keep & back).ravel().astype(bool) & (err.ravel() < 18)
                reliable &= np.linalg.norm(r - p, axis=2).ravel() < 0.75
                p, q = p[reliable, 0], q[reliable, 0]
                x, y = np.rint(q).astype(int).T
                h, w = a.shape
                reliable = (x > 2) & (x < w - 3) & (y > 2) & (y < h - 3)
                reliable &= accept[y.clip(0, h - 1), x.clip(0, w - 1)] > 192
                p, q = p[reliable], q[reliable]
                xyz, ok = triangulate(first, target, p, q)
                if ok.any():
                    x, y = np.rint(p[ok]).astype(int).T
                    yield first, xyz[ok], bgr[y, x, ::-1], p[ok]
        previous = target, current


def compact(xyz, colors, size, maximum):
    """Voxels are in metres. Avoid over-sampling the same high contrast corner."""
    cells = np.rint(xyz / size).astype(np.int64)
    key = cells[:, 0] + (cells[:, 1] << 19) + (cells[:, 2] << 38)
    _, keep = np.unique(key, return_index=True)
    if len(keep) > maximum:
        keep = np.random.default_rng(108).choice(keep, maximum, replace=False)
    return xyz[keep], colors[keep]


def write(root, xyz, colors):
    with (root / "sparse" / "points3D.txt").open("w") as out:
        np.savetxt(
            out, np.column_stack((np.arange(1, len(xyz) + 1), xyz, colors)), fmt="%i %.6f %.6f %.6f %i %i %i 0.5"
        )


def sparse(root, shots):
    points, pixels = [], []
    for name, views in shots.items():
        total = 0
        for shot, xyz, color, _ in tracks(root, views):
            y = xyz[:, 1] - shot.centre[1]
            keep = (y > -2.7) & (y < 28)
            points.append(xyz[keep])
            pixels.append(color[keep])
            total += int(keep.sum())
        print(name, total, "initial landmarks", flush=True)
    if not points:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8)
    return compact(np.concatenate(points), np.concatenate(pixels), 0.065, 230000)


def dense_samples(shot, depth, keep, bgr, ground_height, stride, rng):
    """Anchor a relative inverse-depth estimate using the camera height and local pavement.

    The points only initialize multi-view training. They have no persistent
    camera index and no drive image is included in the exported scene.
    """
    import cv2

    h, w = depth.shape
    valid = cv2.resize(keep, (w, h), interpolation=cv2.INTER_AREA) > 190
    y, x = np.indices(depth.shape)
    below = ((y + 0.5) / h - 0.5) * shot.lens.height / shot.lens.focal
    pavement = (y > h * 0.73) & valid & (depth > 0.15)
    scale = np.median((below / ground_height)[pavement] / depth[pavement]) if pavement.sum() > 100 else 0
    if not np.isfinite(scale) or scale <= 0:
        scale = np.max(below) / ground_height / max(np.percentile(depth, 96), 1.0)
    # The nearest visible asphalt and the sky provide complementary constraints.
    # Depth saturation at the horizon is common. Keep these points distant.
    limit = 0.17 if shot.lens.focal / shot.lens.width > 1 else 0.12
    good = valid & (below < limit)
    row, col = np.nonzero(good)
    k = rng.choice(len(row), size=max(1, len(row) // stride**2), replace=False) if len(row) else np.array([], int)
    row, col = row[k], col[k]
    uv = (np.column_stack([col, row]) + 0.5) * np.divide(shot.lens.shape, (w, h)) - 0.5
    ray = shot.lens.rays(uv)
    inv = depth[row, col] * scale
    # Foreground too distant to touch the road indicates the depth head
    # missed the ground there. Clip against it, never expand towards the lens.
    offset = np.clip(np.quantile(inv, 0.03), 0, 0.0055) if len(inv) else 0
    inv = np.maximum(inv - offset + 1 / 235, ray[:, 1] / (ground_height + 0.55))
    xyz = shot.centre + (ray / np.maximum(inv[:, None], 1 / 255)) @ shot.axis.T
    i, j = np.rint(uv).astype(int).T
    return xyz, bgr[j, i, ::-1]


def seeded(root, shots, motion, offset, network, maximum=225000):
    """Combine measured matches with a sparse sample of the learned depth prior."""
    import cv2

    points, pixels = [], []
    rng = np.random.default_rng(42)
    xyz, color = sparse(root, shots)
    points.append(xyz)
    pixels.append(color)
    for views in shots.values():
        for i, shot in enumerate(views):
            path = root / "images" / "masks" / (shot.stem + ".png")
            keep = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            near = (np.arange(shot.lens.height) - shot.lens.centre[1]) / shot.lens.focal
            if i % 3 == 0:
                bgr = cv2.imread(str(root / "images" / shot.filename))
                depth = network(shot, bgr)
                h_cam = shot.centre[1] - (motion.pos[shot.frame, 1] - offset[1])
                p, col = dense_samples(shot, depth, keep, bgr, h_cam, 4, rng)
                y = p[:, 1] - shot.centre[1]
                dist = np.linalg.norm(p - shot.centre, axis=1)
                ok = (y > -h_cam - 0.5) & (y < 35) & (dist > 2.65) & (dist < 340)
                points.append(p[ok])
                pixels.append(col[ok])
            # Reserve most of the capacity for structures above the textured surface.
            keep[near > 0.155] = 0
            cv2.imwrite(str(path), keep)
    return compact(np.concatenate(points), np.concatenate(pixels), 0.22, maximum)
