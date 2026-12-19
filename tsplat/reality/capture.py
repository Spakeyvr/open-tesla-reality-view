"""Render the saved 3D world using the same viewer and WebGL path as interactive playback."""

from __future__ import annotations

import base64
import os
import re
import threading
from contextlib import contextmanager
from importlib import resources
from pathlib import Path

import numpy as np

from ..render import chromium_args
from .readback import Frames

VIEWER = (
    "world.html",
    "world.js",
    "path.js",
    "cloud.js",
    "road-users.js",
    "car.js",
    "vendor/three/three.module.min.js",
    "vendor/three/three.core.min.js",
    "vendor/three/addons/controls/OrbitControls.js",
    "vendor/three/LICENSE",
)

MODEL_FILES = ("ModelY.glb", "ModelYController.js")
MODEL_VIEWER = (
    "model-y.js",
    "vendor/three/addons/loaders/GLTFLoader.js",
    "vendor/three/addons/utils/BufferGeometryUtils.js",
)


def model_directory():
    """Only take executable controller code from an explicitly trusted local install.

    Never look for model files in a recording, ZIP, or the user's working directory.
    """
    configured = os.environ.get("OTRV_MODEL_Y")
    checkout = Path(__file__).resolve().parents[2]
    if not configured and not (checkout / "pyproject.toml").is_file():
        return None
    root = Path(configured).expanduser().resolve() if configured else checkout / "viewer/models"
    if not configured and not any((root / name).is_file() for name in MODEL_FILES):
        return None
    for name in MODEL_FILES:
        if not (root / name).is_file():
            raise ValueError(f"{name} missing from the configured car folder")
    return root


def scripts():
    src = resources.files("tsplat") / "viewer"
    if not src.is_dir():
        src = Path(__file__).resolve().parents[2] / "viewer"
    model = model_directory()
    for filename in VIEWER + (MODEL_VIEWER if model else ()):
        yield ("index.html" if filename == "world.html" else filename), (src / filename).read_bytes()
    if model:
        for name in MODEL_FILES:
            yield "models/" + name, (model / name).read_bytes()
    yield "play.py", Path(__file__).with_name("local_player.py").read_bytes()
    yield "Open Reality.command", b'#!/bin/sh\ncd -P -- "$(dirname -- "$0")" || exit 1\nexec python3 -I play.py "$@"\n'


def install(folder):
    for name, data in scripts():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (folder / "Open Reality.command").chmod(0o755)


@contextmanager
def viewer(folder, size):
    import cv2
    from playwright.sync_api import sync_playwright

    transfer = Frames(size)
    with transfer.server(folder) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw:
                # The CLI owns cancellation. Avoid a race between Playwright's
                # process-group handler and closing the browser in our finally.
                browser = pw.chromium.launch(
                    channel="chromium", headless=True, args=chromium_args(False), handle_sigint=False
                )
                try:
                    page = browser.new_page(viewport=dict(width=int(size[0]), height=int(size[1])))
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    endpoint = re.compile(rf"http://127\.0\.0\.1:{server.server_port}/[0-9a-f]{{48}}")

                    def console(msg):
                        if msg.type != "error":
                            return
                        # The readback channel handles its own failed POSTs.
                        # Missing models, shaders and scene assets remain fatal.
                        if msg.text.startswith("Failed to load resource") and endpoint.fullmatch(msg.location["url"]):
                            return
                        errors.append(msg.text)

                    page.on("console", console)
                    page.goto(f"http://127.0.0.1:{server.server_port}/?render=1")
                    page.evaluate("async () => {if(!window.world) throw Error('missing viewer');await window.world}")

                    def frame(index, view=None, *, lossless=False):
                        data = page.evaluate(
                            """async ([j, camera, lossless]) => {
                            const world=await window.world;
                            await world.render(j,camera);
                            return world.canvas.toDataURL(lossless?"image/png":"image/jpeg",.988).split(",")[1];
                        }""",
                            [int(index), view, lossless],
                        )
                        if errors:
                            raise RuntimeError("\n".join(errors[-4:]))
                        image = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
                        if image is None or image.shape[1::-1] != size:
                            raise ValueError("invalid render")
                        return image

                    def batch(start, count):
                        images = transfer.read(page, start, count, recover=lambda j: frame(j, lossless=True))
                        if errors:
                            raise RuntimeError("\n".join(errors[-4:]))
                        return images

                    if transfer.limit >= 3:
                        frame.batch = batch
                        frame.limit = transfer.limit
                    yield frame
                finally:
                    browser.close()
        finally:
            server.shutdown()
            worker.join()
