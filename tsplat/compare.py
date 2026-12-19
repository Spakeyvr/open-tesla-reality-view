"""Lay the recorded front frame and a 36 Hz chase export on the same exposure clock."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import hw4, render

SIZE = (2560, 1080)
PANEL = (1256, 814)


def font(px, *, bold=False, mono=False):
    for name, i in [
        ("/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/HelveticaNeue.ttc", int(bold)),
        ("DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), 0),
    ]:
        try:
            return ImageFont.truetype(name, px, index=i)
        except OSError:
            pass
    return ImageFont.load_default(size=px)


def panel(frame):
    import cv2

    h, w = frame.shape[:2]
    width, height = PANEL
    crop_w, crop_h = min(w, round(h * width / height)), min(h, round(w * height / width))
    x, y = (w - crop_w) // 2, (h - crop_h) // 2
    return cv2.resize(frame[y : y + crop_h, x : x + crop_w], PANEL, interpolation=cv2.INTER_AREA)[:, :, ::-1]


def timecode(t):
    mins, hundredths = divmod(round(t * 100), 6000)
    return f"{mins:d}:{hundredths / 100:05.2f}"


def discontinuities(rows):
    return [
        (i, b["seq"] - a["seq"] - 1)
        for i, (a, b) in enumerate(zip(rows, rows[1:], strict=False), 1)
        if b["seq"] != a["seq"] + 1
    ]


def layout(hz, seconds, gaps=()):
    outer = Image.new("RGB", SIZE, "#101318")
    ink = ImageDraw.Draw(outer)
    title, small, speed, counter = font(46, bold=True), font(30), font(57, bold=True), font(32, mono=True)
    for x, label, source in [(20, "Front camera", f"HW4   /   {hz:g} fps"), (1284, "3D replay", "Chase camera")]:
        ink.text((x + 15, 60), label, fill="#f3f5f6", font=title, anchor="lm")
        ink.text((x + PANEL[0] - 15, 60), source, fill="#abb4c1", font=small, anchor="rm")
    ink.rounded_rectangle((350, 1001, 1990, 1009), 4, fill="#36404c")
    ink.text((165, 1007), "km/h", fill="#bcc7d4", font=small, anchor="lm")
    ticks = [(at / hz, count, 350 + round(1640 * at / (hz * seconds))) for at, count in gaps]

    def draw(a, b, t, metres_per_s):
        result = outer.copy()
        ink = ImageDraw.Draw(result)
        ink.text((142, 1004), str(round(metres_per_s * 3.6)), fill="white", font=speed, anchor="rm")
        label = f"{timecode(t)}  /  {timecode(seconds)}" if seconds >= 60 else f"{t:05.2f}  /  {seconds:05.2f} s"
        ink.text((2518, 1006), label, fill="#d8e0ec", font=counter, anchor="rm")
        x = 350 + round(1640 * t / seconds)
        ink.rounded_rectangle((350, 1001, x, 1009), 4, fill="#5093ff")
        gap = None
        for at, count, offset in ticks:
            ink.rectangle((offset - 1, 990, offset + 1, 1020), fill="#ffc16b")
            if at <= t < at + 1.35:
                gap = count
        if gap:
            ink.rectangle((2070, 15, 2540, 95), fill="#101318")
            ink.text((2525, 60), f"Recording gap   +{gap / hz:.2f} s", font=small, anchor="rm", fill="#ffc16b")
        ink.ellipse((x - 9, 996, x + 9, 1014), fill="#d3e6ff")
        rgb = np.array(result)
        rgb[118 : 118 + PANEL[1], 20 : 20 + PANEL[0]] = panel(a)
        rgb[118 : 118 + PANEL[1], 1284 : 1284 + PANEL[0]] = panel(b)
        return rgb

    return draw


def compare(work: Path, data: Path, video: Path, start: float, out: Path):
    try:
        import cv2
    except ImportError as e:
        raise SystemExit("comparison requires OpenCV from the movers extra") from e
    clock = json.loads((work / hw4.CLOCK).read_text())
    hz = clock["fps"]
    if start < 0 or not math.isclose(start * hz, round(start * hz), abs_tol=1e-6):
        raise SystemExit("align --start to the source recording")
    times = clock["frames"][round(start * hz) :]
    if not video.is_file() or out.resolve() == video.resolve() or out.exists():
        raise SystemExit("provide an existing chase video and a new output file")
    cv2.setNumThreads(3)
    chase = cv2.VideoCapture(str(video))
    if not chase.isOpened() or abs(chase.get(cv2.CAP_PROP_FPS) - hz) > 1e-5:
        raise SystemExit(f"render the chase video at the original {hz:g} fps")
    count = int(chase.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 0 < count <= len(times):
        raise SystemExit("the rendered video does not fit the requested window")
    draw = layout(hz, count / hz, discontinuities(times[:count]))

    def frames():
        clip = None
        src = None
        try:
            for i, r in enumerate(times[:count]):
                if r["stamp"] != clip:
                    if src is not None:
                        src.release()
                    clip = r["stamp"]
                    if not hw4.STAMP.fullmatch(clip):
                        raise SystemExit("invalid timestamp in the drive clock")
                    src = cv2.VideoCapture(str(data / "RecentClips" / f"{clip}-front.mp4"))
                    if not src.isOpened():
                        raise SystemExit(f"cannot open the synchronized front camera for {clip}")
                    if r["index"] and not src.set(cv2.CAP_PROP_POS_FRAMES, r["index"]):
                        raise SystemExit("cannot seek the source video")
                if int(src.get(cv2.CAP_PROP_POS_FRAMES)) != r["index"]:
                    raise SystemExit("source frame index does not match the drive clock")
                ok1, a = src.read()
                ok2, b = chase.read()
                if not ok1 or not ok2:
                    raise SystemExit(f"failed to decode frame {i}")
                if i and i % round(10 * hz) == 0:
                    print(f"Compared {i}/{count} frames", flush=True)
                yield draw(a, b, i / hz, r["speed"])
        finally:
            if src is not None:
                src.release()
            chase.release()

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".compare-") as tmp:
        target = Path(tmp) / out.name
        total = render.encode(frames(), target, hz, SIZE)
        if total != count:
            raise SystemExit(f"comparison ended after {total} of {count} frames")
        target.rename(out)
    print(f"Compared {total} aligned frames, source sequences {times[0]['seq']}–{times[total - 1]['seq']} → {out}")
