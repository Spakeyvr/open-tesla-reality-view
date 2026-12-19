"""Read the actual MP4 clocks. Never assume that index i in a pillar is index i in front."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path, PurePosixPath

import numpy as np

from .. import ingest, sei

CAMS = tuple(ingest.CAMS)


def discover(source: Path, cache: Path) -> list[tuple[str, dict[str, Path]]]:
    """Accept an event, TeslaCam tree, one named MP4 with siblings, or a ZIP.
    Deduplicate Recent/Saved copies by stamp, taking one coherent camera group.
    Archive names are never used as paths. Ignore sidecars and AppleDouble files.
    """
    source = source.expanduser().resolve(strict=True)
    cache = cache.expanduser().resolve()
    by_stamp = defaultdict(lambda: defaultdict(dict))

    def register(folder, name, item):
        if m := ingest.CLIP_RE.fullmatch(name):
            stamp, cam = m[1], m[2].lower()
            try:
                datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S")
            except ValueError:
                print(f"Ignoring invalid date in {name}.", flush=True)
                return
            group = by_stamp[stamp][folder]
            if cam in group:
                raise ValueError(f"duplicate recording for {stamp} {cam}")
            group[cam] = item

    if source.is_file() and source.suffix.lower() == ".zip":
        try:
            return unpack(source, cache, register, by_stamp)
        except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as e:
            raise ValueError(f"cannot unpack {source.name} ({e})") from e
    if source.is_file():
        if not (match := ingest.CLIP_RE.fullmatch(source.name)):
            raise ValueError("choose a TeslaCam ZIP, directory or timestamp-camera.mp4 file")
        for path in source.parent.glob(f"{match[1]}-*"):
            if not path.is_symlink() and path.is_file():
                register(str(path.parent), path.name, path)
    else:
        for folder, dirs, names in os.walk(source):
            root = Path(folder)
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and d.casefold() != "__macosx" and root / d != cache
            )
            for name in sorted(names):
                path = root / name
                if ingest.CLIP_RE.fullmatch(name) and not path.is_symlink() and path.is_file():
                    register(folder, name, path)
    return select(by_stamp)


def unpack(source, cache, register, by_stamp):
    with zipfile.ZipFile(source) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename.replace(chr(92), "/"))
            if stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG):
                continue
            if (
                info.is_dir()
                or any(p.startswith(".") or p.casefold() == "__macosx" or ":" in p for p in name.parts)
                or name.is_absolute()
            ):
                continue
            register(str(name.parent), name.name, info)
        groups = select(by_stamp)
        # Changing even one selected ZIP member invalidates its unpacked directory.
        key = hashlib.sha256()
        for stamp, group in groups:
            for cam, info in sorted(group.items()):
                key.update(f"{stamp}:{cam}:{info.file_size}:{info.CRC}\n".encode())
        root = cache / "media" / key.hexdigest()
        if root.parent.is_symlink() or root.is_symlink():
            raise ValueError("refusing a linked media cache")
        root.mkdir(parents=True, exist_ok=True)
        result = []
        for stamp, group in groups:
            paths = {}
            for cam, info in group.items():
                path = root / f"{stamp}-{cam}.mp4"
                if info.file_size > 16 * 1024**3 or info.file_size > 200 * info.compress_size:
                    raise ValueError(f"implausible compressed MP4 size for {path.name}")
                if not cached(path, info):
                    if info.file_size + ingest.HEADROOM > ingest.free_bytes(root):
                        raise ValueError("insufficient free disk space for the compressed drive")
                    with tempfile.TemporaryDirectory(dir=root) as tmp:
                        staged = Path(tmp) / "camera.mp4"
                        with z.open(info) as inp, staged.open("xb") as out:
                            shutil.copyfileobj(inp, out, 1024**2)
                        if staged.stat().st_size != info.file_size:
                            raise ValueError(f"truncated ZIP entry for {path.name}")
                        staged.replace(path)
                paths[cam] = path
            result.append((stamp, paths))
        return result


def cached(path: Path, info: zipfile.ZipInfo) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with path.open("rb") as f:
        while chunk := f.read(1024**2):
            crc = zlib.crc32(chunk, crc)
    return crc == info.CRC


def fingerprint(item):
    if isinstance(item, zipfile.ZipInfo):
        return item.file_size, item.CRC
    with item.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def select(groups):
    chosen = []
    for stamp, folders in sorted(groups.items()):
        candidates = [g for g in folders.values() if "front" in g]
        if candidates:
            best = max(candidates, key=len)
            if len(candidates) > 1:
                for cam in best:
                    if len({fingerprint(g[cam]) for g in candidates if cam in g}) > 1:
                        raise ValueError(f"conflicting {stamp} {cam} recordings. Choose a single event folder.")
                print(f"{stamp} repeated, using one folder with {len(best)} feeds.", flush=True)
            chosen.append((stamp, best))
        else:
            print(f"{stamp} has no front camera, skipping this group.", flush=True)
    if not chosen:
        raise ValueError("no dated TeslaCam front MP4 found in this input")
    return chosen


@dataclass
class Stream:
    path: Path
    size: tuple[int, int]
    fps: Fraction
    pts: np.ndarray
    meta: list[dict]
    seq: np.ndarray | None
    digest: str


def sequence(meta: list[dict], count: int) -> np.ndarray | None:
    if not meta or len(meta) != count or any(not isinstance(m.get("frame_seq_no"), int) for m in meta):
        return None
    seq = np.array([int(m["frame_seq_no"]) & 0xFFFFFFFF for m in meta], np.int64)
    delta = np.diff(seq) % 2**32
    if np.any((delta == 0) | (delta >= 2**31)):
        return None
    return np.r_[seq[0], seq[0] + np.cumsum(delta)]


def packet_metadata(path, packets, width):
    """Tie each Tesla message to its video packet even with audio, B frames or missing SEI."""
    if width not in (1, 2, 4):
        return []
    rows = []
    with path.open("rb") as f:
        for packet in packets:
            row = {}
            pos = int(packet.get("pos", -1))
            end = pos + int(packet["size"])
            while 0 <= pos <= end - width - 2:
                f.seek(pos)
                size = int.from_bytes(f.read(width), "big")
                pos += width + size
                if size < 2 or pos > end:
                    break
                header = f.read(2)
                if len(header) != 2 or header[0] & 31 != 6 or header[1] != 5 or size > 65536:
                    continue
                payload = sei._payload(header + f.read(size - 2))
                data = sei.decode_proto(payload) if payload else None
                if data and isinstance(data.get("frame_seq_no"), int):
                    data["gear"] = sei._label(sei.GEARS, data.get("gear_state", 0))
                    data["autopilot"] = sei._label(sei.AUTOPILOT, data.get("autopilot_state", 0))
                    row = data
                    break
            rows.append(row)
    return rows if any(rows) else []


def probe(path: Path) -> Stream:
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-f",
                "mov",
                "-protocol_whitelist",
                "file",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nal_length_size:packet=pts_time,pos,size,flags",
                "-of",
                "json",
                str(path.resolve()),
            ]
        )
    )
    if not info.get("streams"):
        raise ValueError(f"no video track in {path.name}")
    s = info["streams"][0]
    packets = [p for p in info.get("packets", []) if "D" not in p.get("flags", "")]
    if not packets:
        raise ValueError(f"empty video track in {path.name}")
    pts = np.array([float(packet.get("pts_time", "nan")) for packet in packets])
    rates = [Fraction(s[k]) for k in ("avg_frame_rate", "r_frame_rate") if s.get(k, "0/0") != "0/0"]
    rates = [rate for rate in rates if 0 < rate <= 240]
    if not rates:
        raise ValueError(f"no usable frame rate in {path.name}")
    fps = rates[0]
    if np.all(np.isfinite(pts)):
        order = np.argsort(pts, kind="stable")
        pts = pts[order]
        if len(pts) >= 3 and (interval := np.median(np.diff(pts))) > 0:
            fps = min(rates, key=lambda f: abs(float(f) * interval - 1))
    else:
        pts = np.arange(len(pts)) / float(fps)
        order = np.arange(len(pts))
    meta = packet_metadata(path, packets, int(s.get("nal_length_size", 4))) if s.get("codec_name") == "h264" else []
    # Missing messages do not imply that all following frames occurred earlier.
    meta = [meta[i] for i in order] if len(meta) == len(pts) else []
    seq = sequence(meta, len(pts))
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return Stream(path, (s["width"], s["height"]), fps, pts, meta, seq, digest)


def align(ref: Stream, other: Stream) -> tuple[np.ndarray, str]:
    """Exact SEI joins where available. PTS fallback is explicitly labelled and time bounded."""
    if ref.seq is not None and other.seq is not None:
        a, b = ref.seq, other.seq
        b = b + round((int(a[0]) - int(b[0])) / 2**32) * 2**32
        idx = np.searchsorted(b, a).clip(0, len(b) - 1)
        return np.where(b[idx] == a, idx, -1), "sequence"
    a, b = ref.pts, other.pts
    idx = np.searchsorted(b, a).clip(0, len(b) - 1)
    prev = np.maximum(0, idx - 1)
    idx = np.where(np.abs(b[prev] - a) < np.abs(b[idx] - a), prev, idx)
    idx = np.where(np.abs(b[idx] - a) <= 0.55 / float(other.fps), idx, -1)
    if ref.meta and other.meta:
        # Never let local time override a known counter mismatch, even if a
        # single missing message prevented a complete sequence join.
        exact = {}
        for j, row in enumerate(other.meta):
            if (seq := row.get("frame_seq_no")) is not None:
                exact[seq] = j if seq not in exact else -1
        common = set(exact).intersection(row.get("frame_seq_no") for row in ref.meta)
        reserved = {exact[k] for k in common}
        for i, row in enumerate(ref.meta):
            if idx[i] in reserved:
                idx[i] = -1
            if (seq := row.get("frame_seq_no")) is not None:
                if seq in exact:
                    idx[i] = exact[seq]
                elif idx[i] >= 0 and other.meta[idx[i]]:
                    idx[i] = -1
        return idx, "sequence+local_pts"
    return idx, "local_pts"


@dataclass
class Clip:
    stamp: str
    streams: dict[str, Stream]
    lookup: dict[str, np.ndarray]
    sync: dict[str, str]
    first: int


@dataclass
class Recording:
    clips: list[Clip]
    fps: Fraction
    time: np.ndarray
    cut: np.ndarray
    meta: list[dict]
    segment: np.ndarray

    def span(self, start=0.0, duration=None) -> range:
        if start < 0 or duration is not None and duration <= 0:
            raise ValueError("use a non-negative start and positive duration")
        first = round(start * float(self.fps))
        stop = len(self.time) if duration is None else min(len(self.time), first + round(duration * float(self.fps)))
        if first >= stop:
            raise ValueError("requested span is outside this recording")
        return range(first, stop)

    def locate(self, index: int, camera: str) -> tuple[Stream | None, int]:
        clip = self.clips[self.segment[index]]
        if camera not in clip.lookup:
            return None, -1
        return clip.streams[camera], int(clip.lookup[camera][index - clip.first])

    def groups(self):
        starts = np.flatnonzero(self.cut)
        return zip(starts, np.r_[starts[1:], len(self.time)], strict=True)


def recover(front: Stream, streams: dict[str, Stream]) -> list[dict]:
    """Fill holes only from feeds with identical PTS and no conflicting counters."""
    rows = list(front.meta) or [{} for _ in front.pts]
    if all(rows):
        return rows
    donors = [
        stream.meta
        for name, stream in streams.items()
        if name != "front"
        and stream.meta
        and len(stream.pts) == len(front.pts)
        and np.allclose(stream.pts, front.pts, atol=1e-5, rtol=0)
        and all(
            not a or not b or a["frame_seq_no"] == b["frame_seq_no"] for a, b in zip(rows, stream.meta, strict=True)
        )
    ]
    for i, row in enumerate(rows):
        if not row:
            options = [d[i] for d in donors if d[i]]
            if len({r["frame_seq_no"] for r in options}) == 1:
                rows[i] = max(options, key=len)
    return rows


def open_recording(source: Path, cache: Path) -> Recording:
    clips = []
    elapsed, meta, cuts, segment = [], [], [], []
    rate = prev_date = prev = prev_last = None
    for stamp, paths in discover(source, cache):
        streams = {}
        for name, path in paths.items():
            try:
                streams[name] = probe(path)
            except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError) as e:
                if name == "front":
                    raise
                print(f"Ignoring unreadable {name} for {stamp} ({e}).", flush=True)
        front = streams["front"]
        n = len(front.pts)
        rate = rate or front.fps
        if abs(float(front.fps / rate) - 1) > 0.015:
            raise ValueError("front frame rates change between clips. Choose a single event or rate.")
        rows = recover(front, streams)
        clock = sequence(rows, n)
        reference = replace(front, meta=rows if any(rows) else [], seq=clock)
        if rows != front.meta and any(rows):
            print(f"{stamp} recovered telemetry from matching side clocks.", flush=True)
        lookup, sync = {"front": np.arange(n)}, {"front": "reference"}
        for name, stream in streams.items():
            if name != "front":
                lookup[name], sync[name] = align(reference, stream)
        # Keep every presentation frame. A long USB outage breaks the motion model,
        # whereas normal minute-rollover SEI gaps still have usable elapsed times.
        datestr = datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S")
        dt = 1 / float(rate)
        delta = np.diff(front.pts)
        for i, (a, b) in enumerate(zip(rows[:-1], rows[1:], strict=True)):
            if a and b and delta[i] <= 1.5:
                delta[i] = ((b["frame_seq_no"] - a["frame_seq_no"]) % 2**32) * dt
        boundary = dt
        if prev is not None:
            wall_delta = (datestr - prev_date).total_seconds() - (prev.pts[-1] - prev.pts[0] + dt)
            if prev_last is not None and rows[0]:
                cycles = (rows[0]["frame_seq_no"] - prev_last) % 2**32
                if 0 < cycles * dt <= 3:
                    boundary = cycles * dt
                else:
                    boundary = np.inf
            elif wall_delta > 2.5:
                boundary = np.inf
            if abs(wall_delta) > 5:
                boundary = np.inf
        steps = np.r_[boundary, delta]
        cut = (steps > max(1.5, 3 * dt)) | (steps <= 0)
        if prev is None:
            cut[0] = True
        times = np.cumsum(np.where(cut, dt, steps))
        times += elapsed[-1] if elapsed else -dt
        clips.append(Clip(stamp, streams, lookup, sync, len(elapsed)))
        elapsed.extend(times)
        meta.extend(rows)
        cuts.extend(cut)
        segment.extend([len(clips) - 1] * n)
        prev, prev_date, prev_last = front, datestr, rows[-1].get("frame_seq_no")
        matched = ", ".join(f"{cam} {int((v >= 0).sum())} ({sync[cam]})" for cam, v in lookup.items())
        print(f"{stamp} • {matched}", flush=True)
    return Recording(clips, rate, np.asarray(elapsed), np.asarray(cuts), meta, np.asarray(segment))


class Reader:
    """Sequential reads on a single camera. Close decoders at file boundaries and on Ctrl+C."""

    def __init__(self):
        self.stream = self.cap = self.last = None
        self.i = -1

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = self.stream = self.last = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def frame(self, stream, i):
        import cv2

        if stream is None or i < 0:
            return None

        def restart():
            self.close()
            # Several cameras stay open concurrently. Limit FFmpeg's per-stream
            # decoder pool instead of allocating one worker per core per camera.
            if hasattr(cv2, "CAP_PROP_N_THREADS"):
                self.cap = cv2.VideoCapture(str(stream.path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
            if self.cap is None or not self.cap.isOpened():
                self.cap = cv2.VideoCapture(str(stream.path))
            if not self.cap.isOpened():
                raise ValueError(f"cannot decode {stream.path.name}")
            self.stream = stream
            self.i = -1

        if self.stream is not stream or i < self.i:
            restart()
        if self.i == i:
            return self.last
        if i - self.i > 120 and i < len(stream.pts) and hasattr(cv2, "CAP_PROP_PTS"):
            # Frame-index seeks assume a zero-based constant-rate track. Do
            # not trust POS_FRAMES after seeking, it may just echo the request.
            # Verify the actual decoded timestamp even for reordered B-frames.
            fps = float(stream.fps)
            if self.cap.getBackendName() == "FFMPEG" and np.allclose(
                stream.pts, np.arange(len(stream.pts)) / fps, atol=1e-6, rtol=0
            ):
                if (
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                    and self.cap.grab()
                    and self.cap.get(cv2.CAP_PROP_PTS) == i
                    and abs(self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - stream.pts[i]) <= 1e-6
                ):
                    self.i = int(i)
                else:
                    restart()
        while self.i < i:
            if not self.cap.grab():
                raise ValueError(f"cannot read {stream.path.name} frame {self.i + 1}")
            self.i += 1
        ok, self.last = self.cap.retrieve()
        if not ok:
            raise ValueError(f"cannot decode {stream.path.name} frame {i}")
        return self.last
