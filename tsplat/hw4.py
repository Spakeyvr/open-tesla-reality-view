"""Import a synchronized HW4 drive. Keep elapsed time and compacted video time separate."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import ingest, sei

STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}")
CLOCK = "hw4-clock.json"


def parse_sync(raw: bytes) -> dict[str, list[tuple[int, float]]]:
    """Group contiguous rows by filename stamp. Sequence numbers are the original timebase."""
    groups = {}
    last_seq = -1
    last_stamp = ""
    for n, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), 2):
        try:
            stamp = row["filename_timestamp"]
            index, seq = int(row["output_frame_index"]), int(row["frame_seq_no"])
            yaw = float(row["heading_change_deg"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"invalid sync.csv row {n}: {e}") from e
        if not stamp or not STAMP.fullmatch(stamp) or stamp < last_stamp:
            raise ValueError(f"invalid or out-of-order timestamp at sync.csv row {n}")
        group = groups.setdefault(stamp, [])
        if index != len(group) or seq <= last_seq or not math.isfinite(yaw):
            raise ValueError(f"invalid local index, frame sequence or heading at sync.csv row {n}")
        group.append((seq, yaw))
        last_seq, last_stamp = seq, stamp
    if not groups:
        raise ValueError("empty sync.csv")
    return groups


def probe(path: Path) -> tuple[Fraction, int, tuple[int, int]]:
    """Check constant-rate, presentation-ordered MP4s, as used in the synchronized export."""
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames,has_b_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(raw)["streams"]
    if not streams or streams[0].get("has_b_frames"):
        raise ValueError(f"expected a synchronized MP4 without reordered frames: {path.name}")
    s = streams[0]
    fps = Fraction(s["avg_frame_rate"])
    if fps <= 0 or not str(s.get("nb_frames", "")).isdigit():
        raise ValueError(f"missing frame rate or sample count: {path.name}")
    return fps, int(s["nb_frames"]), (s["width"], s["height"])


def timeline(groups: dict, telemetry: list[dict], fps: float) -> dict:
    """Integrate speed and relative yaw in right/forward metres. Gap crossings are estimates."""
    rows = [(stamp, i, seq, yaw) for stamp, g in groups.items() for i, (seq, yaw) in enumerate(g)]
    seq = np.array([r[2] for r in rows], dtype=np.int64)
    if [r.get("frame_seq_no") for r in telemetry] != seq.tolist():
        raise ValueError("SEI sequence differs from sync.csv")
    speed = np.array([r.get("vehicle_speed_mps", 0.0) for r in telemetry], float)
    if not np.all(np.isfinite(speed)):
        raise ValueError("nonfinite vehicle speed")
    speed[np.abs(speed) < 0.01] = 0
    yaw = np.unwrap(np.deg2rad([r[3] for r in rows]))
    elapsed = (seq - seq[0]) / fps
    ds = (speed[1:] + speed[:-1]) * 0.5 * np.diff(elapsed)
    midpoint = (yaw[1:] + yaw[:-1]) * 0.5
    x = np.r_[0, np.cumsum(ds * np.sin(midpoint))]
    z = np.r_[0, np.cumsum(ds * np.cos(midpoint))]
    gaps = np.flatnonzero(np.diff(seq) > 1) + 1
    cuts = [0, *gaps.tolist(), len(rows)]
    return {
        "fps": fps,
        "clock": "Video uses compacted frames. Elapsed time uses frame_seq_no. Gaps are not observations.",
        "coordinates": "Local right/forward metres from speed and relative heading. Interpolated across gaps. No GPS.",
        "distance_m": round(float(np.sum(np.abs(ds))), 3),
        "spans": [[a, b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)],
        "gaps": [
            {
                "before": int(seq[i - 1]),
                "after": int(seq[i]),
                "missing": int(seq[i] - seq[i - 1] - 1),
                "video_index": int(i),
            }
            for i in gaps
        ],
        "frames": [
            {
                "stamp": stamp,
                "index": idx,
                "seq": k,
                "elapsed": round(float(elapsed[j]), 7),
                "yaw": angle,
                "x": round(float(x[j]), 5),
                "z": round(float(z[j]), 5),
                "speed": float(speed[j]),
            }
            for j, (stamp, idx, k, angle) in enumerate(rows)
        ],
    }


def rear_exclusion(source: Path, size: tuple[int, int]) -> Image.Image:
    """Return white for usable pixels. Accept a binary exclusion image or a bottom-edge profile."""
    if source.suffix.lower() == ".json":
        spec = json.loads(source.read_text())["rearExclusion"]
        width, height = size
        edge = spec["firstExcludedRow"]
        stride = spec["stride"]
        if (
            list(size) != spec["imageSize"]
            or not isinstance(stride, int)
            or stride < 1
            or len(edge) != math.ceil((width - 1) / stride) + 1
            or not all(0 <= v <= height for v in edge)
        ):
            raise ValueError(f"rear exclusion profile must match {size}")
        xs = np.minimum(np.arange(len(edge)) * stride, width - 1)
        boundary = np.floor(np.interp(np.arange(width), xs, edge)) - 3
        usable = np.arange(height)[:, None] < boundary[None, :]
        return Image.fromarray(usable.astype("uint8") * 255)
    with Image.open(source) as mask:
        if mask.size != size:
            raise ValueError(f"rear exclusion mask must match {size}")
        return ImageOps.invert(mask.convert("L").point(lambda v: 255 if v > 127 else 0))


def _unpack(archive: zipfile.ZipFile, stage: Path, rear_mask: Path | None) -> None:
    counts = Counter(archive.namelist())
    if counts["sync.csv"] != 1 or archive.getinfo("sync.csv").file_size > 64 * 1024**2:
        raise ValueError("expected one sync.csv of at most 64 MiB in the ZIP root")
    raw = archive.read("sync.csv")
    groups = parse_sync(raw)
    names = [f"TeslaCam/RecentClips/{stamp}-{cam}.mp4" for stamp in groups for cam in ingest.CAMS]
    for name in names:
        if counts[name] != 1:
            raise ValueError(f"expected exactly one {name}")
    required = sum(archive.getinfo(name).file_size for name in names)
    if required + ingest.HEADROOM > ingest.free_bytes(stage):
        raise ValueError(f"not enough free space for {ingest.gb(required)} of synchronized footage")
    folder = stage / "RecentClips"
    folder.mkdir()
    telemetry = []
    rate = None
    sizes = {}
    for stamp, synced in groups.items():
        expected = [n for n, _ in synced]
        for cam in ingest.CAMS:
            dst = folder / f"{stamp}-{cam}.mp4"
            # Only these generated names are read. Never extract paths or run code supplied by the ZIP.
            with archive.open("TeslaCam/RecentClips/" + dst.name) as src, dst.open("xb") as target:
                shutil.copyfileobj(src, target, 1024**2)
            hz, frames, size = probe(dst)
            rate = rate or hz
            if (rate, len(expected), sizes.setdefault(cam, size)) != (hz, frames, size):
                raise ValueError(f"rate, frame count or camera size mismatch in {dst.name}")
            data = sei.extract(dst)
            if [r.get("frame_seq_no") for r in data] != expected:
                raise ValueError(f"SEI sequence differs from sync.csv in {dst.name}")
            if cam == "front":
                telemetry.extend(data)
        print(f"{stamp}: {len(expected)} instants verified across {len(ingest.CAMS)} views", flush=True)
    clock = timeline(groups, telemetry, float(rate))
    clock["sizes"] = sizes
    (stage / "sync.csv").write_bytes(raw)
    (stage / CLOCK).write_text(json.dumps(clock, allow_nan=False))
    if rear_mask:
        (stage / "egomask").mkdir()
        rear_exclusion(rear_mask, sizes["back"]).save(stage / "egomask/back.png")
    print(f"{len(telemetry)} instants, {len(clock['gaps'])} sequence gaps, {clock['distance_m']:.1f} m estimated")


def import_drive(src: Path, dest: Path, rear_mask: Path | None = None) -> None:
    """Publish a complete index only after every view passes the checks."""
    dest = dest.expanduser().absolute()
    if dest.exists():
        raise SystemExit(f"{dest} already exists. Choose a new --data directory for this drive.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".hw4-") as tmp:
            stage = Path(tmp) / "drive"
            stage.mkdir()
            with zipfile.ZipFile(src.expanduser()) as archive:
                _unpack(archive, stage, rear_mask)
            idx = ingest.build_index(stage)
            for clip in idx:
                clip["cams"] = {c: str(dest / "RecentClips" / Path(p).name) for c, p in clip["cams"].items()}
            (stage / "index.json").write_text(json.dumps(idx, indent=1))
            stage.rename(dest)
    except (ValueError, zipfile.BadZipFile, RuntimeError, EOFError, ZeroDivisionError) as e:
        raise SystemExit(f"cannot import synchronized drive: {e}") from e
    print(f"Drive ready in {dest}")


def window(index: Path, selected: list[dict], start: float, dur: float, fps: float) -> dict | None:
    """Select a contiguous slice on the *video* clock. Don't step over missing camera exposures."""
    path = index.parent / CLOCK
    if not path.is_file():
        return None
    doc = json.loads(path.read_text())
    hz = doc["fps"]
    lookup = {}
    for row in doc["frames"]:
        lookup.setdefault(row["stamp"], []).append(row)
    rows = [r for c in selected for r in lookup[c["timestamp"]]]
    begin, stop = round(start * hz), round((start + dur) * hz)
    if (
        not math.isclose(start * hz, begin, abs_tol=1e-6)
        or not math.isclose(hz / fps, round(hz / fps), abs_tol=1e-6)
        or not 0 < fps <= hz
    ):
        raise SystemExit(f"align --start to a source frame and choose --fps that divides {hz:g}")
    if stop > len(rows) or begin < 0 or stop <= begin:
        raise SystemExit("window is outside the synchronized recording")
    chosen = rows[begin:stop]
    for a, b in zip(chosen, chosen[1:], strict=False):
        if b["seq"] != a["seq"] + 1:
            raise SystemExit(f"sequence gap {a['seq']} to {b['seq']} in the window. Choose a span from {CLOCK}.")
    return {"fps": hz, "frames": chosen, "step": round(hz / fps)}


def save_window(work: Path, clock: dict, trim: dict | None, count: int) -> float:
    """Write the exposure map and return the duration of the retained source frames."""
    first = trim["kept_frames"][0] if trim else 0
    step = clock["step"]
    frames = clock["frames"][first * step : (first + count) * step]
    samples = frames[::step]
    if len(samples) != count:
        raise SystemExit("frame extraction and synchronized clock disagree")
    (work / CLOCK).write_text(json.dumps({"fps": clock["fps"], "step": step, "frames": frames}, allow_nan=False))
    with (work / "exposures.csv").open("w", newline="") as fp:
        dst = csv.writer(fp)
        dst.writerow(
            ["sample", "filename_timestamp", "output_frame_index", "frame_seq_no", "elapsed_s", "heading_change_deg"]
        )
        for j, r in enumerate(samples):
            dst.writerow([j, r["stamp"], r["index"], r["seq"], r["elapsed"], r["yaw"]])
    return len(frames) / clock["fps"]
