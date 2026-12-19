"""Small local CPU rasterizer. No display, OpenGL context or GPU is required."""

from __future__ import annotations

import ctypes as ct
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


@functools.cache
def _native():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="otrv-raster-") as directory:
        path = Path(directory) / "raster.so"
        try:
            subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++17", "-shared", "-O3", "-fPIC", str(source), "-o", str(path)],
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as err:
            raise RuntimeError("Traffic mesh rendering requires a C++17 compiler (set CXX to its path)") from err
        lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    num = ct.c_int
    for func, args in (
        (lib.depth, [ptr]),
        (lib.unwrap, [ptr, ptr]),
        (lib.draw, [ptr, num, num, ptr, ptr, ptr, num]),
        (lib.staggered, [ptr, num, num, ptr, ptr, ptr, num]),
    ):
        func.argtypes = [num, num, num, ptr, ptr, *args]
        func.restype = None
    return lib


def _check(array, dtype, shape):
    if array.dtype != dtype or array.shape != shape or not array.flags.c_contiguous:
        raise ValueError(f"expected a contiguous {dtype} array of shape {shape}")
    return array.ctypes.data


def _mesh(points, triangles):
    if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError("invalid triangle indices")
    if not np.isfinite(points).all():
        raise ValueError("invalid projected coordinates")
    return (
        len(triangles),
        _check(points, np.float32, (len(points), 3)),
        _check(triangles, np.int32, (len(triangles), 3)),
    )


def depth(size, points, triangles):
    w, h = size
    out = np.full((h, w), np.inf, np.float32)
    _native().depth(w, h, *_mesh(points, triangles), out.ctypes.data)
    return out


def unwrap(size, uv, triangles, attrs):
    w, h = size
    points = np.column_stack((uv, np.ones(len(uv), np.float32)))
    out = np.zeros((h, w, 6), np.float32)
    _native().unwrap(w, h, *_mesh(points, triangles), _check(attrs, np.float32, (len(points), 6)), out.ctypes.data)
    return out


def draw(points, triangles, attrs, texture, zbuffer, color, oriented=0, stagger=False):
    h, w = zbuffer.shape
    th, tw = texture.shape[:2]
    if min(tw, th) < 2 or not np.isfinite(attrs).all() or not (zbuffer.flags.writeable and color.flags.writeable):
        raise ValueError("invalid rasterization inputs")
    draw_pass = _native().staggered if stagger else _native().draw
    draw_pass(
        w,
        h,
        *_mesh(points, triangles),
        _check(attrs, np.float32, (len(points), 4)),
        tw,
        th,
        _check(texture, np.uint8, (th, tw, 3)),
        _check(zbuffer, np.float32, (h, w)),
        _check(color, np.uint8, (h, w, 3)),
        oriented,
    )
