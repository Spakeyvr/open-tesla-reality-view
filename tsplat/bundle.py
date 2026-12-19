"""Make a local, self-contained viewer without raw training data or build dependencies."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import serve

LAUNCH = """#!/bin/sh
cd "$(dirname "$0")" || exit 1
exec python3 -B replay.py
"""

ENTRY = """

if __name__ == "__main__":
    import sys
    import webbrowser
    try:
        with make_server(Path(__file__).resolve().parent / "scene", 0) as srv:
            url = f"http://127.0.0.1:{srv.server_port}/?intro=0"
            print(f"Replay open at {url}\\nPress Ctrl+C here to stop.", flush=True)
            if "--no-browser" not in sys.argv:
                webbrowser.open(url)
            srv.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        print("\\nReplay stopped.")
"""

GUIDE = """# Local replay

On macOS, double-click **Open Replay.command**. You can also run `python3 replay.py` from this folder.
Leave the terminal open while you watch. Press Ctrl+C in the terminal to stop.

- Press Space to play or pause and drag the timeline to seek.
- Click any camera feed to move to that view. Press 1 to return to the chase camera.
- Drag the view to orbit. Click the speed unit to switch between km/h and mph.
- The blue line follows the recorded path. Object locations and unseen surfaces are estimates.

The folder contains video, camera poses and vehicle telemetry. Keep it private.
The server binds to this computer only. The viewer needs a WebGL 2 browser and Python 3.9 or newer.
"""


def copy_scene(src: Path, scene: Path, names: tuple[str, ...]) -> None:
    scene.mkdir(parents=True)
    for name in (
        *names,
        "scene.ply",
        "path.json",
        "telemetry.json",
        "collision.json",
        "road.json",
        "traffic.json",
        "backdrop.json",
    ):
        if (src / name).is_file():
            shutil.copyfile(src / name, scene / name)
    for name in ("vendor", "cams", "road", "traffic", "backdrop"):
        if (src / name).is_dir():
            shutil.copytree(src / name, scene / name, ignore=shutil.ignore_patterns(".*"))
    # Always use the built-in car. Private user-installed models and music do not belong in an export.
    features = json.loads((src / "features.json").read_text())
    # A portable replay must stay local even if a future recording includes GPS.
    features.update({"model": False, "sounds": [], "offline": True})
    (scene / "features.json").write_text(json.dumps(features))


def launcher(stage: Path, name: str, guide: str) -> None:
    (stage / "replay.py").write_text(Path(serve.__file__).read_text() + ENTRY)
    mac = stage / f"Open {name}.command"
    mac.write_text(LAUNCH)
    mac.chmod(0o755)
    (stage / "README.md").write_text(guide)
    license_file = Path(__file__).resolve().parent.parent / "LICENSE"
    if license_file.is_file():
        shutil.copyfile(license_file, stage / "LICENSE")


def build(src: Path, dest: Path, names: tuple[str, ...]) -> None:
    dest = dest.expanduser().absolute()
    if dest.exists():
        raise SystemExit(f"{dest} already exists. Choose a new replay folder.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".replay-") as tmp:
        stage = Path(tmp) / "bundle"
        copy_scene(src, stage / "scene", names)
        launcher(stage, "Replay", GUIDE)
        stage.rename(dest)
    print(f"Local viewer saved to {dest}. Keep the video and telemetry private.")
