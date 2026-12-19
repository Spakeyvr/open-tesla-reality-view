"""Interruptible local MP4 export. Checkpoint closed GOPs, publish only verified movies."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np


def probe_movie(path: Path, count: int, shape, rate):
    """Check that the encoder or concatenation did not silently drop, duplicate or retime samples."""
    result = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=width,height,nb_read_packets,duration,avg_frame_rate,time_base:packet=pts",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    if not result.get("streams"):
        raise ValueError(f"{path.name} has no video stream")
    s = result["streams"][0]
    if (
        (s["width"], s["height"]) != shape
        or int(s.get("nb_read_packets", 0)) != count
        or abs(float(s["duration"]) * float(rate) - count) > 0.08
    ):
        raise ValueError(f"wrong size, frame count or duration in {path.name}")
    # B frames can arrive out of display order. Check every presentation
    # instant using integer ticks, including both sides of part boundaries.
    packets = result.get("packets", ())
    try:
        ticks = sorted(int(p["pts"]) for p in packets)
        stride = 1 / (Fraction(s["time_base"]) * Fraction(rate))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as err:
        raise ValueError(f"invalid presentation timestamps in {path.name}") from err
    if len(ticks) != count or any(t * stride.denominator != i * stride.numerator for i, t in enumerate(ticks)):
        raise ValueError(f"missing, repeated or retimed presentation timestamps in {path.name}")
    return s


@contextmanager
def encoder(path, shape, rate):
    w, h = shape
    fps = f"{rate.numerator}/{rate.denominator}"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        fps,
        "-i",
        "pipe:0",
        "-an",
        "-threads",
        "4",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-g",
        str(max(1, round(float(rate) * 2))),
        "-video_track_timescale",
        str(rate.numerator),
        "-movie_timescale",
        str(rate.numerator),
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:

        def write(pixels):
            if pixels.shape != (h, w, 3) or pixels.dtype != np.uint8:
                raise ValueError("unexpected frame size or format")
            process.stdin.write(memoryview(np.ascontiguousarray(pixels)))

        yield write
        process.stdin.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass


class Comparison:
    """Full front and virtual views at a common height with time outside the pictures."""

    def __init__(self, front_shape, chase):
        import cv2

        self.h = chase.height
        self.left = 2 * round(self.h * front_shape[0] / front_shape[1] / 2)
        self.gap = 2 * max(1, round(self.h / 250))
        self.top = 2 * max(11, round(self.h * 0.029))
        self.w = self.left + self.gap + chase.width
        self.shape = (self.w, self.top + self.h)
        self.frame = np.empty((self.top + self.h, self.w, 3), np.uint8)
        self.frame[:] = (19, 16, 14)
        self.scale = self.top / 72
        self.font = cv2.FONT_HERSHEY_DUPLEX
        self.thick = max(1, round(self.scale * 1.6))
        for label, x in (("Front camera", 0), ("Reality View", self.left + self.gap)):
            cv2.putText(
                self.frame,
                label,
                (x + int(self.top * 0.35), int(self.top * 0.66)),
                self.font,
                self.scale,
                (242, 242, 242),
                self.thick,
                cv2.LINE_AA,
            )
        self.header = self.frame[: self.top].copy()

    def draw(self, front, bgr, time):
        import cv2

        self.frame[: self.top] = self.header
        total = round(time * 1000)
        minutes, ms = divmod(total, 60000)
        label = f"{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}"
        width = cv2.getTextSize(label, self.font, self.scale, self.thick)[0][0]
        cv2.putText(
            self.frame,
            label,
            (self.w - width - int(self.top * 0.35), int(self.top * 0.66)),
            self.font,
            self.scale,
            (195, 195, 195),
            self.thick,
            cv2.LINE_AA,
        )
        # Letterbox if the source aspect changes at a recording boundary.
        area = self.frame[self.top :, : self.left]
        h, w = front.shape[:2]
        ratio = min(self.h / h, self.left / w)
        tw, th = max(1, round(w * ratio)), max(1, round(h * ratio))
        x, y = (self.left - tw) // 2, (self.h - th) // 2
        if tw != self.left or th != self.h:
            area[:] = 0
        cv2.resize(front, (tw, th), dst=area[y : y + th, x : x + tw], interpolation=cv2.INTER_AREA)
        self.frame[self.top :, self.left + self.gap :] = bgr
        return self.frame


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scene_hash(folder):
    digest = hashlib.sha256()
    for item in sorted(folder.rglob("*")):
        if item.is_file():
            digest.update(item.relative_to(folder).as_posix().encode())
            digest.update(file_hash(item).encode())
    return digest.hexdigest()


def export_key(rec, span, chase, weights, compare, options):
    """Checkpoints are specific to source bytes, geometry, detector and renderer revision."""
    from .capture import scripts

    key = hashlib.sha256()
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in {".py", ".cpp", ".h", ".js"}:
            key.update(path.name.encode())
            key.update(path.read_bytes())
    for name, script in sorted(scripts()):
        key.update(name.encode())
        key.update(script)
    key.update(str(rec.fps).encode())
    key.update(rec.time.tobytes())
    key.update(rec.cut.tobytes())
    for clip in rec.clips:
        key.update(clip.stamp.encode())
        for name, stream in sorted(clip.streams.items()):
            key.update((name + stream.digest).encode())
    key.update(repr((span, chase, file_hash(weights), compare, options)).encode())
    return key.hexdigest()


def _finished(directory, shapes, rate, count):
    try:
        if not (directory / "complete.json").is_file():
            return False
        listing = json.loads((directory / "complete.json").read_text())
        for name, shape in shapes.items():
            path = directory / name
            if listing.get(name) != file_hash(path):
                return False
            probe_movie(path, count, shape, rate)
        return True
    except (ValueError, TypeError, KeyError, AttributeError, OSError, subprocess.CalledProcessError):
        return False


def _render(span, render, first, write, progress):
    """Keep Playwright on its calling thread. Only one writer owns both encoders."""
    if not hasattr(render, "batch"):
        for i in span:
            write(i, render(i - first))
            if i % 10 == 0 or i + 1 == span.stop:
                progress(i + 1)
        return

    def encode(start, frames):
        for i, frame in enumerate(frames, start=start):
            write(i, frame)
        return start + len(frames)

    with ThreadPoolExecutor(max_workers=1) as writer:
        pending = None
        for start in range(span.start, span.stop, render.limit):
            count = min(render.limit, span.stop - start)
            frames = render.batch(start - first, count)
            if len(frames) != count:
                raise ValueError("incomplete render batch")
            if pending is not None:
                progress(pending.result())
            pending = writer.submit(encode, start, frames)
        if pending is not None:
            progress(pending.result())


def write_part(root, shapes, rec, span, render, first, source, comparison, progress):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with ExitStack() as stack:
            outputs = {
                name: stack.enter_context(encoder(stage / name, shape, rec.fps)) for name, shape in shapes.items()
            }

            def write(i, bgr):
                outputs["view.mp4"](bgr)
                if comparison:
                    real = source.frame(*rec.locate(i, "front"))
                    outputs["pair.mp4"](comparison.draw(real, bgr, i / float(rec.fps)))

            _render(span, render, first, write, progress)
        listing = {}
        for name, shape in shapes.items():
            probe_movie(stage / name, len(span), shape, rec.fps)
            listing[name] = file_hash(stage / name)
            (stage / name).replace(root / name)
        marker = stage / "complete.json"
        marker.write_text(json.dumps(listing))
        marker.replace(root / marker.name)


def _publish(source, dest):
    """Preserve any file created by another process during rendering."""
    try:
        os.link(source, dest)
    except FileExistsError:
        raise
    except OSError:
        # External FAT drives may lack hard links.
        with source.open("rb") as src, dest.open("xb") as out:
            try:
                shutil.copyfileobj(src, out, 1024**2)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise


def assemble(destinations, parts, root, shapes, span, rate, report, scene=None):
    """Numeric part names are generated locally. A drive or ZIP never supplies a concat script."""
    with ExitStack() as stack:
        ready = []
        for name, dest in destinations.items():
            staging = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=dest.parent)))
            output = staging / name
            # Write a private manifest so another process cannot change which parts we read.
            with tempfile.NamedTemporaryFile(mode="w", dir=root, suffix=".txt") as manifest:
                manifest.writelines(f"file {part}/{name}\n" for part in parts)
                manifest.flush()
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-nostdin",
                        "-n",
                        "-f",
                        "concat",
                        "-safe",
                        "1",
                        "-i",
                        manifest.name,
                        "-map",
                        "0:v:0",
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                        "-video_track_timescale",
                        str(rate.numerator),
                        "-movie_timescale",
                        str(rate.numerator),
                        str(output),
                    ],
                    check=True,
                )
            result = probe_movie(output, len(span), shapes[name], rate)
            report.setdefault("outputs", {})[name] = {**result, "sha256": file_hash(output)}
            ready.append((output, dest))
        path = ready[0][0].with_suffix(".json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        ready.append((path, destinations["view.mp4"].with_suffix(".json")))
        for _, dest in ready:
            if dest.exists():
                raise FileExistsError(f"output already exists: {dest}")
        world = destinations["view.mp4"].with_suffix(".world")
        published = []
        try:
            for src, dest in ready:
                _publish(src, dest)
                published.append((dest, dest.stat()))
            if scene is not None:
                if world.exists() or world.is_symlink():
                    raise FileExistsError(f"output already exists: {world}")
                scene.rename(world)
        except BaseException:
            for dest, stat in published:
                if dest.exists() and os.path.samestat(dest.stat(), stat):
                    dest.unlink()
            raise
