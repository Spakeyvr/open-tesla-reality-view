"""Assemble an offline player with frame-checked side cameras and local 3D chapters."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from . import bundle, drive, hw4, ingest, prep

GUIDE = """# HW4 drive

Double-click **Open Drive.command** on macOS, or run `python3 replay.py` from this folder.
Press Ctrl+C in the terminal to stop playback and close the local server.

- Use **Replay** to watch the chase view. **Camera** shows a recorded feed.
- Select any camera thumbnail to compare it with the reconstruction. **Fit both** shows the full frames.
- Click the speed to switch units. The graph shows recorded speed. Amber ticks mark gaps.
- Use the chapter picker, drag the timeline, or step one frame at a time with the arrow keys.
- **Explore 3D** opens the current section at the selected time. Drag to orbit and press 1 to return.
- Press Space to play or pause, Shift plus an arrow to jump five seconds, or F for full screen.

The standalone video is `scene/Drive.mp4`. Watching it requires no server.
The full player uses Python 3.9 or newer. The 3D scenes need WebGL 2.
Everything runs locally. The folder contains camera footage and telemetry. Keep it private.
"""


def identity(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def camera_sources(data: Path, rows: list[dict], cam: str):
    """A clock alone cannot tell two encodes or different masks of the same drive apart."""
    return {stamp: identity(data / "RecentClips" / f"{stamp}-{cam}.mp4") for stamp, _, _ in drive.ranges(rows)}


def reconstruction_sources(data: Path, rows: list[dict]):
    """Fingerprint every video and optional fixed camera mask used by preparation."""
    sources = {}
    for cam in ingest.CAMS:
        mask = data / "egomask" / f"{cam}.png"
        sources[cam] = {
            "videos": camera_sources(data, rows, cam),
            "mask": identity(mask) if mask.is_file() else None,
        }
    return sources


def cameras(data: Path, cache: Path):
    """Export all feeds once. Reuse an export only for the same recording and resolution."""
    cache.mkdir(parents=True, exist_ok=True)
    clock = json.loads((data / hw4.CLOCK).read_text())
    rows, hz = clock["frames"], clock["fps"]
    key = identity(data / hw4.CLOCK)
    for cam in ingest.CAMS:
        width = 1280 if cam == "front" else 800
        dest = cache / f"{cam}.mp4"
        stamp = dest.with_suffix(".json")
        if dest.exists() and not stamp.is_file():
            raise SystemExit(f"{dest} has no preview cache record. Choose a new --feeds directory.")
        options = {"clock": key, "width": width, "count": len(rows), "sources": camera_sources(data, rows, cam)}
        if dest.is_file() and stamp.is_file():
            saved = json.loads(stamp.read_text())
            checksum = saved.pop("output", None)
            if saved == options and checksum == identity(dest) and drive.count_frames(dest, hz) == len(rows):
                print(f"{cam} reusing {len(rows)} recorded exposures", flush=True)
                continue
        print(f"{cam} preparing {len(rows)} recorded exposures", flush=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix=".preview-") as tmp:
            path = Path(tmp) / dest.name
            drive.export_source(data, rows, cam, hz, path, width)
            options["output"] = identity(path)
            record = Path(tmp) / stamp.name
            record.write_text(json.dumps(options))
            record.replace(stamp)
            path.replace(dest)
        print(f"{cam} verified {len(rows)} at {hz:g} fps", flush=True)


def validate(plan, clock, work: Path):
    """Clips may overlap for training. The visible intervals must tile the video exactly."""
    position = 0
    runs = set()
    for entry in plan:
        name, start, end = entry["name"], entry["showFrom"], entry["showUntil"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in runs:
            raise SystemExit("use unique, local run names in the chapter list")
        if not (isinstance(start, int) and isinstance(end, int) and position == start < end <= len(clock["frames"])):
            raise SystemExit(f"missing or repeated video time at {name}")
        runs.add(name)
        position = end
        local = json.loads((work / name / hw4.CLOCK).read_text())
        first = entry["globalIndex"]
        if not (isinstance(first, int) and 0 <= first <= start and end <= first + len(local["frames"])):
            raise SystemExit(f"visible portion of {name} extends outside its camera window")
        if entry.get("n", len(local["frames"])) != len(local["frames"]):
            raise SystemExit(f"the length of {name} differs from the plan")
        if local["fps"] != clock["fps"] or local["frames"] != clock["frames"][first : first + len(local["frames"])]:
            raise SystemExit(f"{name} uses different exposures than the master recording")
    if position != len(clock["frames"]) or not plan or position < 2:
        raise SystemExit("the chapters do not cover the full drive")
    return position


def timeline(plan, clock, credit=None):
    rows = clock["frames"]
    chapters = [
        {
            "title": f"{i:02} · {row.get('title', row['name'])}",
            "begin": row["showFrom"],
            "end": row["showUntil"],
            "offset": row["globalIndex"],
            "scene": "scenes/" + row["name"],
        }
        for i, row in enumerate(plan, 1)
    ]
    return {
        "fps": clock["fps"],
        "speed": [round(row["speed"], 5) for row in rows],
        "sequence": [row["seq"] for row in rows],
        "chapters": chapters,
        "gaps": [{"at": g["video_index"], "missing": g["missing"]} for g in clock["gaps"]],
        "credit": credit,
    }


def video_info(video: Path):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,profile,width,height,time_base,pix_fmt",
            "-of",
            "json",
            str(video),
        ]
    )
    streams = json.loads(result)["streams"]
    if not streams or streams[0]["codec_name"] != "h264":
        raise SystemExit(f"expected H.264 chase footage in {video}")
    return streams[0]


def check_times(video: Path, fps: float, count: int):
    """Check every presentation timestamp, including the first frame after each cut."""
    step = 1 / (Fraction(video_info(video)["time_base"]) * Fraction(str(fps)))
    rows = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts", "-of", "json", str(video)]
    )
    stamps = sorted(int(r["pts"]) for r in json.loads(rows)["packets"])
    if len(stamps) != count or any(abs(stamp - round(i * step)) > 1 for i, stamp in enumerate(stamps)):
        raise SystemExit(f"presentation times in {video.name} do not match the drive")


def metadata(plan, fps, credit):
    """Write chapter boundaries in source frames. FFmpeg escapes are local to each field."""

    def field(value):
        return re.sub(r"[=;#\\]", lambda m: "\\" + m[0], " ".join(value.splitlines()))

    rate = Fraction(str(fps))
    lines = [";FFMETADATA1"]
    if credit:
        lines.append("comment=" + field(credit))
    for row in plan:
        lines.extend(
            [
                "[CHAPTER]",
                f"TIMEBASE={rate.denominator}/{rate.numerator}",
                f"START={row['showFrom']}",
                f"END={row['showUntil']}",
                "title=" + field(row.get("title", row["name"])),
            ]
        )
    return "\n".join(lines) + "\n"


def join(plan, movies: Path, fps: float, out: Path, *, credit=None):
    """Losslessly remux uniform H.264 exports without rounding section lengths to milliseconds."""
    files = ["ffconcat version 1.0"]
    first = None
    total = 0
    for entry in plan:
        name = entry["name"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise SystemExit("invalid movie name")
        src = movies / f"{name}.mp4"
        n = entry["showUntil"] - entry["showFrom"]
        if not src.is_file() or drive.count_frames(src, fps) != n:
            raise SystemExit(f"expected {n} rendered frames in {src}")
        info = video_info(src)
        if first is not None and info != first:
            raise SystemExit(f"incompatible video streams at {name}")
        first = info
        files.extend([f"file {src.name}", f"duration {n / fps:.9f}"])
        total += n
    with (
        tempfile.NamedTemporaryFile(mode="w", dir=movies, suffix=".ffconcat") as names,
        tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".ffmeta") as tags,
    ):
        names.write("\n".join(files) + "\n")
        names.flush()
        tags.write(metadata(plan, fps, credit))
        tags.flush()
        prep.ff(
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            names.name,
            "-f",
            "ffmetadata",
            "-i",
            tags.name,
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(out),
        )
    if drive.count_frames(out, fps) != total:
        raise SystemExit("assembled chase video lost frames")
    check_times(out, fps, total)
    print(f"Verified {total} chase frames and presentation times at {fps:g} fps.")


def write_player(root: Path, manifest: dict):
    from .__main__ import viewer_file

    for name in ("drive.html", "drive.css", "drive.js"):
        dest = "index.html" if name.endswith(".html") else name
        (root / dest).write_bytes(viewer_file(name).read_bytes())
    (root / "drive.json").write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False))


def check_scene(src: Path, rows: list[dict], hz: float):
    """The interactive view uses a separate set of camera files and telemetry per section."""
    for required in ("scene.ply", "path.json", "telemetry.json"):
        if not (src / required).is_file() or not (src / required).stat().st_size:
            raise SystemExit(f"incomplete interactive scene in {src}: missing {required}")
    path = json.loads((src / "path.json").read_text())
    if set(path["cams"]) != set(ingest.CAMS) or abs(path["dur"] * hz - len(rows)) >= 0.5:
        raise SystemExit(f"camera list or duration differs from the synchronized window in {src}")
    telemetry = json.loads((src / "telemetry.json").read_text())
    if [v.get("seq") for v in telemetry] != [v["seq"] for v in rows]:
        raise SystemExit(f"interactive telemetry in {src} does not match the recorded exposures")
    for cam in ingest.CAMS:
        video = src / "cams" / f"{cam}.mp4"
        if not video.is_file() or drive.count_frames(video, hz) != len(rows):
            raise SystemExit(f"missing or truncated camera footage in {video}")
        check_times(video, hz, len(rows))


def build(work: Path, plan_path: Path, data: Path, movies: Path, feeds: Path, dest: Path):
    from .__main__ import VIEWER_FILES, install_viewer

    doc = json.loads(plan_path.read_text())
    plan = doc["chapters"]
    clock = json.loads((data / hw4.CLOCK).read_text())
    validate(plan, clock, work)
    dest = dest.expanduser().absolute()
    if dest.exists():
        raise SystemExit(f"{dest} already exists. Choose a new drive folder.")
    for entry in plan:
        root = work / entry["name"]
        rows = json.loads((root / hw4.CLOCK).read_text())["frames"]
        check_scene(root / "viewer", rows, clock["fps"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".drive-") as tmp:
        stage = Path(tmp) / "bundle"
        scene = stage / "scene"
        (scene / "cams").mkdir(parents=True)
        join(plan, movies, clock["fps"], scene / "Drive.mp4", credit=doc.get("credit"))
        prep.ff("-i", str(scene / "Drive.mp4"), "-frames:v", "1", "-q:v", "3", str(scene / "first.jpg"))
        cameras(data, feeds)
        for cam in ingest.CAMS:
            file = f"{cam}.mp4"
            check_times(feeds / file, clock["fps"], len(clock["frames"]))
            shutil.copyfile(feeds / file, scene / "cams" / file)
        for entry in plan:
            name = entry["name"]
            src = work / name / "viewer"
            install_viewer(src)
            bundle.copy_scene(src, scene / "scenes" / name, VIEWER_FILES)
            print(f"Included interactive scene {name}.", flush=True)
        write_player(scene, timeline(plan, clock, doc.get("credit")))
        bundle.launcher(stage, "Drive", GUIDE)
        if doc.get("source"):
            (stage / "SOURCE.md").write_text(doc["source"])
        stage.rename(dest)
    print(f"Local drive saved to {dest}. Keep the video and telemetry private.")
