"""Playback on the compacted HW4 clock. No frames are generated for missing source exposures."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from itertools import groupby
from pathlib import Path

from . import hw4, ingest, prep, sei, traffic


def ranges(rows):
    for stamp, part in groupby(rows, key=lambda a: a["stamp"]):
        samples = list(part)
        first = samples[0]["index"]
        if not hw4.STAMP.fullmatch(stamp) or first < 0 or any(a["index"] != first + i for i, a in enumerate(samples)):
            raise SystemExit("invalid or discontinuous camera frame numbers")
        yield stamp, first, first + len(samples)


def count_frames(video: Path, fps: float) -> int:
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,avg_frame_rate",
            "-of",
            "json",
            str(video),
        ]
    )
    stream = json.loads(result)["streams"][0]
    num, den = stream["avg_frame_rate"].split("/")
    if not math.isclose(int(num) / int(den), fps, abs_tol=1e-5):
        raise SystemExit(f"unexpected camera frame rate in {video}")
    return int(stream["nb_frames"])


def export_source(data, rows, cam, fps, dest, width, *, step=1, start_number=None):
    """Concatenate exact source frame ranges and reset timestamps to the compact clock."""
    if cam not in ingest.CAMS or not rows or step <= 0 or width <= 0:
        raise SystemExit("invalid camera selection")
    inputs, filters, labels = [], [], []
    for i, (stamp, first, end) in enumerate(ranges(rows)):
        video = data / "RecentClips" / f"{stamp}-{cam}.mp4"
        if not video.is_file():
            raise SystemExit(f"missing camera source {video.name}")
        inputs.extend(["-threads", "3", "-i", str(video)])
        filters.append(f"[{i}:v:0]trim=start_frame={first}:end_frame={end},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    chain = f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0"
    if step != 1:
        chain += f",select='not(mod(n,{step}))'"
    chain += f",scale='min({width},iw)':-2:flags=lanczos,settb=AVTB,setpts=N/({fps / step:.12g}*TB)[out]"
    filters.append(chain)
    args = [*inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-an", "-r", f"{fps / step:g}"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if start_number is not None:
        prep.ff(*args, "-q:v", "2", "-start_number", str(start_number), str(dest))
    else:
        prep.ff(
            *args,
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-g",
            str(max(1, round(fps / 2))),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        )
        if count_frames(dest, fps / step) != math.ceil(len(rows) / step):
            raise SystemExit(f"export lost synchronization for {cam}")


def stopped_window(clock, source, additional):
    """Only reuse the last solved pose while speed and heading stay stationary."""
    base, step = source["frames"], source["step"]
    if additional <= 0 or len(base) % step or source["fps"] != clock["fps"]:
        raise SystemExit("use a complete sampled window followed by a positive number of stopped frames")
    start = next((i for i, row in enumerate(clock["frames"]) if row["seq"] == base[0]["seq"]), -1)
    final = start + len(base) + additional
    if start < 0 or final > len(clock["frames"]) or clock["frames"][start : final - additional] != base:
        raise SystemExit("window does not match the synchronized drive")
    rows = clock["frames"][start:final]
    last = base[-step]
    for row in rows[len(base) - step :]:
        if abs(row["speed"]) > 0.03 or abs(row["yaw"] - last["yaw"]) > 0.2:
            raise SystemExit(f"vehicle moves at sequence {row['seq']}. Limit the extension to the stop.")
    return {**source, "frames": rows}


def read_telemetry(data, rows, fps):
    """Read each real SEI sample by sequence. Use compacted time for the viewer."""
    values = {}
    for stamp, _, _ in ranges(rows):
        for r in sei.extract(data / "RecentClips" / f"{stamp}-front.mp4"):
            values[r["frame_seq_no"]] = r
    if any(row["seq"] not in values for row in rows):
        raise SystemExit("missing telemetry for the requested interval")
    records = [dict(values[r["seq"]], frame_seq_no=i) for i, r in enumerate(rows)]
    tel = prep.telemetry(records, fps, 0, len(rows) / fps, min_dt=0)
    for r, s in zip(tel, rows, strict=True):
        r.update(relativeHeading=s["yaw"], seq=s["seq"], mph=round(s["speed"] * 2.23694, 5))
    return tel


def hold(work: Path, dest: Path, data: Path, additional: int, weights: Path, device: str | None):
    """Make a second, playback-only run. Preserve the trained scene and all original camera solves."""
    if dest.exists():
        raise SystemExit(f"choose a new run name. {dest} already exists")
    src = json.loads((work / hw4.CLOCK).read_text())
    window = stopped_window(json.loads((data / hw4.CLOCK).read_text()), src, additional)
    rows, hz, step = window["frames"], window["fps"], window["step"]
    meta = json.loads((work / "meta.json").read_text())
    path = json.loads((work / "viewer/path.json").read_text())
    initial, samples = len(path["frames"]), len(rows[::step])
    if len(src["frames"]) != step * initial:
        raise SystemExit("source camera poses and recording do not agree")
    duration = len(rows) / hz
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        out = stage / "viewer"
        out.mkdir(parents=True)
        for f in ["path.json", "scene.ply", "collision.json", "road.json", "backdrop.json"]:
            if (work / "viewer" / f).exists():
                shutil.copyfile(work / "viewer" / f, out / f)
        for folder in ["road", "backdrop"]:
            if (work / "viewer" / folder).exists():
                shutil.copytree(work / "viewer" / folder, out / folder)
        shutil.copytree(work / "sparse/0", stage / "sparse/0")
        shutil.copyfile(work / "calibration.json", stage / "calibration.json")
        hw4.save_window(stage, window, None, samples)
        path["dur"] = duration
        path["frames"].extend(dict(path["frames"][-1], t=round(i * step / hz, 6)) for i in range(initial, samples))
        (out / "path.json").write_text(json.dumps(path))
        (out / "telemetry.json").write_text(json.dumps(read_telemetry(data, rows, hz)))
        meta.update(dur=duration, holdFrom=initial, frames=dict.fromkeys(meta["cams"], samples))
        (stage / "meta.json").write_text(json.dumps(meta))
        for cam in meta["cams"]:
            print(f"Restoring {cam} through the stop", flush=True)
            export_source(data, rows, cam, hz, out / "cams" / f"{cam}.mp4", 640)
            export_source(
                data,
                rows[-additional:],
                cam,
                hz,
                stage / "images" / cam / "%05d.jpg",
                meta["width"],
                step=step,
                start_number=initial,
            )
            if len(list((stage / "images" / cam).glob("*.jpg"))) != samples - initial:
                raise SystemExit("unexpected number of stopped samples")
        traffic.segment(stage, weights, device, meta["width"], batch=3)
        for cam in meta["cams"]:
            for folder, ext in [("images", "jpg"), ("instances", "png")]:
                for f in (work / folder / cam).glob(f"*.{ext}"):
                    shutil.copyfile(f, stage / folder / cam / f.name)
            detections = Path("instances") / cam / "detections.json"
            merged = json.loads((work / detections).read_text()) | json.loads((stage / detections).read_text())
            if sorted(merged) != [f"{i:05d}" for i in range(samples)]:
                raise SystemExit("missing instance masks at the stop")
            (stage / detections).write_text(json.dumps(merged))
        # On macOS, the PyTorch and PyCOLMAP wheels can bring incompatible copies
        # of OpenMP. Never load the two native runtimes into the same process.
        child = subprocess.run([sys.executable, "-m", "tsplat.actors", str(stage)])
        if child.returncode:
            raise SystemExit(130 if child.returncode == -2 else child.returncode)
        stage.rename(dest)
    print(f"Playback extended by {additional / hz:.2f} s with the last calibrated pose and recorded traffic.")
