"""Complete the unobserved surfaces of a car using its measured paint and incident light."""

from __future__ import annotations

import numpy as np


def _chart(atlas, mesh, name):
    x, y, w, h = mesh.charts[name]
    return atlas[y : y + h, x : x + w]


def _color(color, mask, default, q=55):
    samples = color[mask]
    if len(samples) < 16:
        return np.asarray(default, np.float32)
    return np.percentile(samples[:: max(1, len(samples) // 10000)], q, axis=0).astype(np.float32)


def _trim(atlas, mesh, paint, sky, box=False):
    """Tread, sidewall, machined rim and motion-softened spokes in radial coordinates."""
    wheel = _chart(atlas, mesh, "wheel")
    y, x = np.mgrid[-1 : 1 : complex(0, len(wheel)), -1 : 1 : complex(0, len(wheel))]
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    light = np.clip(float(sky.mean()) / 165, 0.13, 1.3)
    v = 18 + 13 * np.exp(-(((r - 0.85) / 0.115) ** 2)) + 4 * np.cos(r * 155)
    v[r > 0.967] = 15
    v[r < 0.67] = 39
    spokes = np.cos(9 * a + 3 * r)
    v += ((r > 0.156) & (r < 0.61)) * (32 + 29 * spokes + 11 * np.cos(18 * a + 5 * r))
    v += 85 * np.exp(-(((r - 0.623) / 0.027) ** 2)) + 23 * np.exp(-(((r - 0.675) / 0.011) ** 2))
    v += 44 * np.exp(-(((r - 0.13) / 0.05) ** 2))
    wheel[:] = np.clip(v[..., None] * light * np.array([1.04, 1.04, 0.98]), 0, 255)
    trim = _chart(atlas, mesh, "trim")
    trim[:] = np.clip(np.array([18, 19, 17]) * light, 0, 255)
    reflected = (0.13, 1.16) if box else (0.35, 0.76)
    trim[:, 8:12] = np.clip(np.linspace(*reflected, len(trim))[:, None, None] * sky, 0, 255)
    trim[:, 12:] = np.clip(np.linspace(0.37, 1.08, len(trim))[:, None, None] * paint, 0, 255)


def _pickup(color, top, x, y, z, paint, sky, light):
    """Unobserved cab and bed materials, underneath the measured pixels.

    The rear camera can see a following pickup's nose but no part of its
    bed. Use the same geometry and paint as the observed parts. The small
    centre lens is a passive dark reflector, with no inferred brake state.
    """
    ax = abs(x)
    liner = top & (z > 0.024) & (z < 0.345)
    if liner.any():
        edge = np.minimum.reduce([0.89 - ax[liner], (z[liner] - 0.028) * 4, (0.34 - z[liner]) * 4])
        occlusion = 1 - 0.44 * np.exp(-np.maximum(0, edge) * 9)
        floor = 28 + 5.5 * np.cos(x[liner] * np.pi / 0.085)
        rail = 39 + 14 * np.exp(-(((ax[liner] - 0.892) / 0.014) ** 2))
        value = np.where(edge > 0.02, occlusion * floor, rail)
        color[liner] = value[:, None] * light * np.array([1.04, 1.03, 0.97])

    cab = top & (z >= 0.345) & (z < 0.389)
    if cab.any():
        u, v = x[cab], y[cab]
        # A rounded rectangular reveal, black perimeter seal, tinted glass,
        # window channels and a highlight along the sill.
        dx = abs(u) - (0.68 - 0.33 * (v - 0.66))
        dy = abs(v - 0.804) - 0.098
        edge = np.hypot(np.maximum(dx, 0), 2 * np.maximum(dy, 0)) + np.minimum(np.maximum(dx, 2 * dy), 0)
        base = paint * (0.78 + 0.29 * np.clip((v - 0.69) / 0.28, 0, 1))[:, None]
        shade = 0.105 + 0.11 * np.clip((v - 0.73) / 0.185, 0, 1) + 0.023 * np.cos(4 * u - 16 * v)
        shade -= 0.060 * np.exp(-(((abs(u) - 0.221) / 0.018) ** 2))
        shade += 0.032 * np.exp(-(((abs(u) - 0.239) / 0.012) ** 2))
        shade += 0.037 * np.exp(-(((v - 0.694) / 0.009) ** 2))
        glass = sky * shade[:, None] + np.array([10, 10, 7]) * light
        seal = np.array([18, 19, 18]) * light
        base[edge < 0.048] = seal
        amount = np.clip((0.017 - edge) / 0.013, 0, 1)
        base += (glass - base) * amount[:, None]
        band = np.maximum(abs(u) / 0.193, abs(v - 0.956) / 0.019)
        base[band < 1.17] = seal
        base[band < 0.88] = np.array([27, 24, 76]) * light
        color[cab] = base

    roof = top & (z >= 0.389) & (z < 0.644)
    if roof.any():
        edge = ax[roof] / 0.777
        shape = np.clip(np.minimum(z[roof] - 0.389, 0.62 - z[roof]) * 25, 0, 1)
        ribs = 0.022 * np.cos(edge * np.pi / 0.18) - 0.032 * np.sin(edge * np.pi / 0.18)
        color[roof] *= (1 + shape * (ribs - 0.16 * edge**8))[:, None]


def finish(mesh, track, views, rows, cols, texels, pixels, strength, walls):
    import cv2

    kind = track.kind
    w, h, length = track.size
    x, y, z = (texels[:, :3] / np.asarray([w / 2, h, length], np.float32)).T
    z = z + 0.5
    nx, ny, nz = texels[:, 3:].T
    ax = abs(x)
    body = (abs(nx) > 0.60) & (y > 0.38) & (y < 0.56) & (z > 0.24) & (z < 0.75)
    visible = strength > 0.40
    base = views[0].obs.color[1] if views else [97, 99, 94]
    paint = _color(pixels, body & visible, _color(pixels, visible & (y > 0.30) & (y < 0.58), base, 63), 60)
    if kind == 2 and views and all(abs(np.sin(v.azimuth)) < 0.52 for v in views):
        # A grille is a poor estimate of the paint on the unseen cab. Use
        # the camera's vehicle-wide estimate when we have only axial views.
        paint = np.asarray(np.median([v.obs.color[1] for v in views], axis=0), np.float32)
    if kind == 3:
        paint = _color(pixels, (strength > 0.14) & (abs(nx) > 0.7) & (y > 0.45) & (z < 0.70), paint, 78)
    ambient = views[0].ambient if views else None
    sky = np.array([170, 174, 166], np.float32)
    if ambient is not None:
        sky = _color(ambient, ambient.mean(axis=-1) > 0, sky, 77)
    light = np.clip(float(sky.mean()) / 165, 0.14, 1.27)
    # Convex lacquer panels reflect the elevated sky, while vertical panels
    # retain the observed paint. Reconstruct only what the low cameras missed.
    up = np.clip(ny, 0, 1)
    shade = (0.73 + 0.29 * np.clip(y * 1.95, 0, 1)) * (1 + 0.049 * nx + 0.033 * nz)
    gloss = up**4 * (0.30 + 0.055 * np.sin(x * 5 + z * 13) + 0.061 * np.cos(x * 3 - z * 9))
    if kind == 3:
        gloss = up * 0.13
    color = paint * shade[:, None] * (1 - gloss[:, None]) + sky * gloss[:, None]

    def tint(mask, value):
        color[mask] = np.asarray(value) * light

    def groove(d, width=0.004, amount=0.36):
        color[:] *= (1 - amount * np.exp(-((d / width) ** 2)))[:, None]

    # The roof and both inclined windscreens are separate surfaces from
    # the side glass. The inclinations follow the same class-specific stations.
    rear0, rear1, front0, front1 = (
        (0.135, 0.301, 0.575, 0.709),
        (0.014, 0.093, 0.611, 0.748),
        (0.346, 0.378, 0.65, 0.76),
        (0.716, 0.721, 0.812, 0.857),
        (0.0, 0.026, 0.964, 1),
        (0.009, 0.058, 0.755, 0.871),
    )[kind]
    is_top = (rows >= mesh.charts["top"][1]) & (rows < mesh.charts["top"][1] + mesh.charts["top"][3])
    side = rows < mesh.charts["top"][1]
    rear = (rows >= mesh.charts["rear"][1]) & (cols < mesh.charts["front"][0])
    front = (rows >= mesh.charts["front"][1]) & ~rear
    if kind in (0, 1, 2, 5):
        cabin = is_top & (z > rear1) & (z < front0)
        groove(np.where(cabin, ax - 0.705, 2), 0.011, 0.46)
        if kind in (1, 5):
            groove(np.where(cabin, ax - 0.667, 2), 0.015, -0.17)
    if kind == 3:
        # Preserve panel-sized markings only where the entire side is measured.
        # Avoid glass on the flat box and record the specular edge of the rail.
        cargo = side & (z < 0.715)
        groove(np.where(cargo, y - 0.968, 2), 0.007, 0.39)
        groove(np.where(cargo, y - 0.282, 2), 0.008, 0.29)
        groove(np.where(cargo, z - 0.70, 2), 0.005, 0.32)
        box = is_top & (z < 0.716)
        # Raised perimeter rails, standing seams and diffuse mottling of a
        # weathered aluminium roof. All spacings in physical units.
        rib = np.remainder(z * length + 0.32, 0.64) - 0.32
        metal = paint * 0.32 + sky * 0.68
        color[box] = metal * (1 + 0.028 * np.cos(z[box] * 22) + 0.014 * np.cos(x[box] * 17))[:, None]
        groove(np.where(box, rib, 2), 0.014, 0.18)
        # Diffuse highlights along slightly crowned aluminium sheets.
        color[box] *= (0.975 + 0.036 * np.cos(4 * x[box] + 2 * z[box]) + 0.017 * np.cos(10 * rib[box]))[:, None]
        groove(np.where(box, rib - 0.022, 2), 0.015, -0.11)
        # A soft occlusion band under the rolled return gives the roof
        # depth even when the transverse seams are smaller than a pixel.
        edge = np.minimum((1 - ax) * w * 0.5, np.minimum(z, 0.706 - z) * length)
        dist = np.maximum(0, edge[box] - 0.057)
        color[box] *= (1.025 - 0.27 * np.exp(-dist / 0.055) - 0.041 * x[box] ** 2)[:, None]
        groove(np.where(rear, x, 2), 0.014, 0.37)
        groove(np.where(rear, ax - 0.895, 2), 0.014, 0.26)
    glass = is_top & (ax < 0.732) & (((z > rear0) & (z < rear1) & (kind < 3)) | ((z > front0) & (z < front1)))
    glass |= side & (y > 0.62) & (y < 0.953) & (z > rear0 + 0.035) & (z < front1 - 0.031) & (kind != 5)
    if kind == 3:
        glass &= z > 0.723
    if kind in (1, 4, 5):
        glass |= rear & (y > 0.61) & (y < 0.91) & (ax < 0.71)
    tint(glass, [40, 43, 41])
    reflection = 0.28 * up**2 + 0.047 * np.cos(9 * x + 14 * z) + 0.045 * (1 - np.abs(nx))
    color[glass] += sky * reflection[glass, None]
    groove(np.where(side & (kind < 3) & (z > rear0) & (z < front1), y - 0.609, 2), 0.007, 0.52)
    groove(np.where(side & (kind < 3) & (y > 0.18) & (y < 0.909), z - 0.465, 2), 0.003, 0.39)
    groove(np.where(side, y - 0.184, 2), 0.012, 0.29)
    tint((rear | front) & (y < 0.19), [31, 33, 30])
    if kind != 3:
        lamp = (ax > 0.45) & (y > 0.344 + 0.04 * ax) & (y < 0.421 + 0.064 * ax)
        tint(rear & lamp, [27, 30, 123])
        tint(front & lamp, [156, 165, 156])
        tint(front & (ax < 0.47) & (y > 0.22) & (y < 0.385), [31, 36, 35])
        tint(rear & (ax < 0.19) & (y > 0.236) & (y < 0.316), [131, 138, 130])

    atlas = np.zeros((*mesh.atlas_size[::-1], 3), np.uint8)
    # If only one broadside is available, a bilateral transfer beats inventing
    # the side glass, door handles and trim. Never mirror plates or end panels.
    observed = np.zeros_like(atlas)
    confidence = np.zeros(atlas.shape[:2], np.float32)
    observed[rows, cols] = pixels.clip(0, 255)
    confidence[rows, cols] = strength
    for target, source in (("left", "right"), ("right", "left")):
        dest = _chart(confidence, mesh, target)
        src = _chart(confidence, mesh, source).copy()
        other = _chart(observed, mesh, source).copy()
        if kind == 3:
            src[:, : round(0.71 * src.shape[1])] = 0
        use = dest < src * 0.72
        _chart(observed, mesh, target)[use] = other[use]
        dest[use] = src[use] * 0.72
    blend = np.clip((confidence[rows, cols] - 0.082) / 0.255, 0, 1)
    blend = blend**2 * (3 - 2 * blend)
    if kind == 3 and walls:
        # Keep the signage on one continuous aluminium sheet. Transfer the
        # opposite wall in reversed longitudinal order to preserve text, and
        # feather its image into the measured sheet colour at clipped edges.
        graphic = np.zeros_like(confidence)
        for sign, name in ((-1, "left"), (1, "right")):
            own = sign in walls
            _, indices, photo = walls[sign if own else -sign]
            base = np.percentile(photo[:: max(1, len(photo) // 5000)], 62, axis=0)
            region = cargo & (x * sign > 0)
            color[region] = base * (0.963 + 0.037 * y[region, None])
            blend[region] = 0
            i, j, cw, ch = mesh.charts[name]
            other = mesh.charts[name if own else ("right" if name == "left" else "left")]
            v = rows[indices] - other[1]
            u = cols[indices] - other[0]
            if not own:
                u = round(cw * 0.725) - u
            keep = (u > 0.045 * cw) & (u < 0.665 * cw) & (v > 0.079 * ch) & (v < 0.605 * ch)
            rr, cc = v[keep] + j, u[keep] + i
            observed[rr, cc] = photo[keep]
            graphic[rr, cc] = 1
            patch = _chart(graphic, mesh, name)
            distance = cv2.distanceTransform(patch.astype(np.uint8), cv2.DIST_L2, 3)
            patch[:] = np.clip(distance / (0.071 * ch), 0, 1)
        blend[cargo] = graphic[rows[cargo], cols[cargo]]
        groove(np.where(cargo, y - 0.966, 2), 0.007, 0.39)
        groove(np.where(cargo, y - 0.287, 2), 0.011, 0.30)
        groove(np.where(cargo, y - 0.306, 2), 0.008, -0.15)
        groove(np.where(cargo, z - 0.70, 2), 0.005, 0.32)
        groove(np.where(cargo, z - 0.017, 2), 0.004, 0.27)
        tint(cargo & (z < 0.047) & (z > 0.025) & (y > 0.324) & (y < 0.354), [27, 28, 139])
    if kind == 2:
        _pickup(color, is_top, x, y, z, paint, sky, light)
        blend[is_top & (z > 0.021) & (z < 0.355)] = 0
    if kind == 3:
        # A low camera can see the windshield but almost none of the bonnet.
        # Suppress duplicate windshield pixels projected onto the hood, while
        # keeping the front view on the grille and on the vertical nose.
        hood = is_top & (z > front1)
        blend[hood] *= np.clip((z[hood] - 0.935) / 0.041, 0, 1)
        groove(np.where(hood, ax - 0.63, 2), 0.024, 0.09)
        groove(np.where(hood, ax - 0.67, 2), 0.025, -0.066)
    if kind != 3:
        # Wheel centers vary between manufacturers. Rebuild the narrow
        # cladding around an arch so no moving wheel is baked into the fender.
        wheel_dist = np.minimum(abs(texels[:, 2] - mesh.axles[0]), abs(texels[:, 2] - mesh.axles[1]))
        radial = np.hypot(wheel_dist, np.maximum(0, texels[:, 1] - mesh.radius)) / mesh.radius
        edge = np.where(side, radial, 10)
        rim = np.clip((edge - 1.10) / 0.22, 0, 1)
        relief = 1 + 0.088 * np.exp(-(((edge - 1.32) / 0.10) ** 2))
        lower = np.clip((y - 0.23) / 0.25, 0.45, 1)
        lip = np.array([32, 34, 33]) * light if kind in (1, 2) else paint * 0.65
        use = side & (edge < 2.1) & (y < 0.56)
        color[use] = (rim[use, None] * paint + (1 - rim[use, None]) * lip) * (lower[use] * relief[use])[:, None]
        blend[use] *= np.clip((edge[use] - 1.29) / 0.59, 0, 1)
        # A truncated side image can end inside the actual tire. Long pickup
        # overhangs then get a second wheel printed onto the bumper. Continue
        # the cladding to the end cap below the lamp line.
        overhang = side & (texels[:, 2] > mesh.axles[1])
        height = texels[overhang, 1] / mesh.radius
        panel = np.clip((height - (2.43 if kind == 2 else 1.95)) / 0.6, 0, 1)
        blend[overhang] *= panel**2 * (3 - 2 * panel)
        lower_lip = np.clip((height - 0.93) / 0.18, 0, 1)
        color[overhang] = lower_lip[:, None] * color[overhang] + (1 - lower_lip[:, None]) * lip
        groove(np.where(overhang, y - 0.28, 2), 0.012, 0.21)
    color += (observed[rows, cols] - color) * blend[:, None]
    atlas[rows, cols] = np.clip(color, 0, 255)
    # Pad the UV borders before bilinear sampling to suppress dark edge seams.
    known = np.zeros_like(confidence)
    known[rows, cols] = 1
    for _ in range(2):
        neighbours = cv2.boxFilter(known, -1, (3, 3), normalize=False)
        fill = (known == 0) & (neighbours > 0)
        spread = cv2.boxFilter(atlas, cv2.CV_32F, (3, 3), normalize=False)
        atlas[fill] = (spread[fill] / neighbours[fill, None]).clip(0, 255)
        known[fill] = 1
    _trim(atlas, mesh, paint, sky, box=kind == 3)
    return atlas
