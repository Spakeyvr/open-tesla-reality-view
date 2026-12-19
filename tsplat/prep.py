"""Turn one 4- or 6-camera clip window into a COLMAP-ready dataset + viewer assets.

work/<name>/
  images/<cam>/00000.jpg          frames sampled at --fps (default 6) from every camera
  masks/<cam>/00000.jpg.png  COLMAP masks (black = ignore): ego-car body (+ movers if requested)
  sky/<cam>/00000.jpg.png    sky masks (white = sky; see sky.py), sky.json: sky colours for the viewer
  rig_config.json            approximate Tesla camera layout, refined by COLMAP bundle adjustment
  pairs.txt                  rig-aware match list (same cam over time + overlapping neighbours; windows scale with fps)
  viewer/cams/<cam>.mp4      trimmed, downscaled clips for the side panel
  viewer/telemetry.json      SEI speed/GPS/steering at ~10 Hz (if the clip has it)
  meta.json                  clip id, playback duration, cameras
"""

from __future__ import annotations

import datetime as _dt
import importlib.util
import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, median_filter

from . import holdout, hw4, sei, sky
from .ingest import CAMS

# Which cameras can see the same scene (spatially, allowing for car motion over time).
NEIGHBOURS = {
    "front": ["left_pillar", "right_pillar"],
    "left_pillar": ["front", "left_repeater"],
    "right_pillar": ["front", "right_repeater"],
    "left_repeater": ["left_pillar", "back"],
    "right_repeater": ["right_pillar", "back"],
    "back": ["left_repeater", "right_repeater"],
}
# 4-camera cars (no pillar cams, e.g. many HW3 cars): the front and repeater views only share scenery
# after the car drives past it, so they are paired across a wider time window.
NEIGHBOURS_4CAM = {
    "front": ["left_repeater", "right_repeater"],
    "left_repeater": ["front", "back"],
    "right_repeater": ["front", "back"],
    "back": ["left_repeater", "right_repeater"],
}


def neighbours(cams: list[str]) -> dict[str, list[str]]:
    table = NEIGHBOURS if {"left_pillar", "right_pillar"} & set(cams) else NEIGHBOURS_4CAM
    return {c: [n for n in table.get(c, []) if n in cams] for c in cams}


# Approximate camera layout (yaw degrees, right = +; position metres in the front camera's frame:
# x right, y down, z forward). Only a starting point: COLMAP refines it.
RIG = {
    "front": (0, (0.0, 0.0, 0.0)),
    "left_pillar": (-60, (-0.85, 0.15, -1.0)),
    "right_pillar": (60, (0.85, 0.15, -1.0)),
    "left_repeater": (-140, (-0.95, 0.55, 0.9)),
    "right_repeater": (140, (0.95, 0.55, 0.9)),
    "back": (180, (0.0, 0.55, -3.0)),
}
MOVER_CLASSES = {0, 1, 2, 3, 5, 7}  # COCO: person, bicycle, car, motorcycle, bus, truck
DARK_FRAC = 0.6  # a frame this much darker than the frames before and after it is part of a fade


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def video_fps(path: str) -> float:
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate",  # some Tesla clips report r_frame_rate=10000/1 (a timebase)
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    num, _, den = r.stdout.strip().partition("/")
    return float(num) / float(den or 1)


def extract_frames(
    cams: dict, out: Path, start: float, dur: float, fps: float, width: int, step: int | None = None
) -> None:
    for cam, path in cams.items():
        d = out / "images" / cam
        d.mkdir(parents=True, exist_ok=True)
        # ffmpeg's fps filter samples near a bin centre. A synchronized archive names the
        # exact first exposure, so keep frames 0, step, ... instead of shifting all poses.
        sample = f"select='not(mod(n,{step}))'" if step else f"fps={fps}"
        ff(
            "-ss",
            str(start),
            "-t",
            str(dur),
            "-i",
            path,
            "-vf",
            f"{sample},scale='min({width},iw)':-2",
            *(["-fps_mode", "vfr"] if step else []),
            "-q:v",
            "2",
            "-start_number",
            "0",
            str(d / "%05d.jpg"),
        )


def fade_frames(out: Path, cams: list[str], n: int, fps: float) -> set[int]:
    """Frames that are part of a fade to black, padded by the part-faded frames either side.
    TeslaCam clips can fade to black between two drives inside one window, and COLMAP and Brush break
    on it. A fade is a dip: on most cameras at once (median over cameras) the frame is much darker than
    the frames both before and after it, so night driving, dusk, or a dark start are not fades."""
    luma = np.array(
        [np.median([_gray(out / "images" / c / f"{i:05d}.jpg", (64, 40)).mean() for c in cams]) for i in range(n)]
    )
    dark: set[int] = set()
    for i in range(1, n - 1):
        ref = min(np.median(luma[:i]), np.median(luma[i + 1 :]))
        if luma[i] < DARK_FRAC * ref:
            # Extend through the contiguous dark interval so long fades near either end don't
            # collapse the prefix/suffix median and leave trailing black frames unmasked.
            thresh = DARK_FRAC * ref
            for step in (-1, 1):
                k = i
                while 0 < k < n - 1 and luma[k] < thresh:
                    dark.add(k)
                    k += step
    pad = max(1, round(fps / 3))
    return {j for i in dark for j in range(i - pad, i + pad + 1) if 0 <= j < n}


def longest_clean_run(n: int, bad: set[int]) -> tuple[int, int]:
    """[a, b) of the longest stretch of frames with no bad frame in it."""
    best, a = (0, 0), None
    for i in range(n + 1):
        if i == n or i in bad:
            if a is not None and i - a > best[1] - best[0]:
                best = (a, i)
            a = None
        elif a is None:
            a = i
    return best


def trim_frames(out: Path, cams: list[str], a: int, b: int, n: int) -> None:
    """Keep frames [a, b) of every camera (a camera's extra tail frames stay when b == n),
    renumbered from 00000."""
    for c in cams:
        d = out / "images" / c
        for f in sorted(d.glob("*.jpg")):
            i = int(f.stem)
            if i < a or (b < n and i >= b):
                f.unlink()
        for f in sorted(d.glob("*.jpg")):
            f.rename(d / f"{int(f.stem) - a:05d}.jpg")


def drop_fades(out: Path, cams: list[str], start: float, fps: float) -> tuple[float, dict | None]:
    """Cut the window down to its longest stretch without a fade to black. Returns the new start
    time and what was dropped (None when the window was clean)."""
    n = min(len(list((out / "images" / c).glob("*.jpg"))) for c in cams)
    bad = fade_frames(out, cams, n, fps) if n >= 3 else set()
    if not bad:
        return start, None
    a, b = longest_clean_run(n, bad)
    if b - a < max(3, round(2 * fps)):
        raise SystemExit(
            f"the window fades to black (frames {min(bad)}-{max(bad)}) and has no clean stretch of 2 s or more; "
            "pick another --start"
        )
    trim_frames(out, cams, a, b, n)
    new_start = round(start + a / fps, 3)
    print(
        f"fade to black at frames {min(bad)}-{max(bad)} (likely a cut between two drives): "
        f"keeping frames {a}-{b - 1} of {n}, start {start:g}s -> {new_start:g}s"
    )
    return new_start, {"fade_frames": sorted(bad), "kept_frames": [a, b], "of": n}


def _body_region(cam: str, h: int, w: int) -> np.ndarray:
    """Where the car's own body can appear in each camera (keeps sky out of the mask)."""
    region = np.zeros((h, w), bool)
    if cam == "back":
        region[int(h * 0.60) :] = True
    elif cam in ("left_pillar", "right_pillar", "front"):
        region[int(h * 0.80) :] = True
    elif cam in ("left_repeater", "right_repeater"):  # body hugs one side edge; check both
        region[int(h * 0.15) :, : int(w * 0.25)] = True
        region[int(h * 0.15) :, int(w * 0.75) :] = True
    return region


def _to_keep_mask(body: np.ndarray, region: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    body = binary_closing(binary_opening(body & region, iterations=2), iterations=4) & region
    keep = np.where(body, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(keep).resize(size, Image.NEAREST))


def _gray(src, size=(320, 240)) -> np.ndarray:
    return np.asarray(Image.open(src).convert("L").resize(size), np.float32)


def build_ego_masks(index: str, out_dir: str, max_clips: int = 40) -> None:
    """Best ego mask: the body looks identical across *different drives*, everything else doesn't.
    Grabs one mid-clip frame per camera from up to `max_clips` clips and keeps low-variance pixels."""
    # Sentry clips are recorded parked, often many at one spot, so the whole scene looks "still"
    # across them; use driving clips only.
    clips = [c for c in json.loads(Path(index).read_text()) if len(c["cams"]) >= 4 and c["kind"] != "SentryClips"]
    clips = clips[:: max(1, len(clips) // max_clips)][:max_clips]
    if len(clips) < 8:
        raise SystemExit(f"need >= 8 clips from different places for a good ego mask, have {len(clips)}")
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for cam in CAMS:
        srcs = [c["cams"][cam] for c in clips if cam in c["cams"]]
        if len(srcs) < 8:
            continue
        stack, size = [], None
        for src in srcs:
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-ss",
                    "20",
                    "-i",
                    src,
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-",
                ],
                capture_output=True,
            )
            if not r.stdout:
                continue
            im = Image.open(io.BytesIO(r.stdout))
            size = size or im.size
            stack.append(_gray(io.BytesIO(r.stdout)))
        if len(stack) < 8:
            continue
        spread = np.median(np.abs(np.stack(stack) - np.median(stack, 0)), 0)
        still = median_filter(spread, size=5) < 6.0
        Image.fromarray(_to_keep_mask(still, _body_region(cam, *still.shape), size)).save(od / f"{cam}.png")
        print(f"ego mask {cam}: {len(stack)} clips")


def ego_mask(frames: list[Path], cam: str, prebuilt: Path | None = None) -> np.ndarray:
    """255 = keep. Uses <data>/egomask/<cam>.png (from `otrv egomask`) when present;
    otherwise guesses from this window: pixels that barely change while driving."""
    size = Image.open(frames[0]).size
    if prebuilt and (prebuilt / f"{cam}.png").exists():
        return np.asarray(Image.open(prebuilt / f"{cam}.png").convert("L").resize(size, Image.NEAREST))
    stack = np.stack([_gray(f) for f in frames[:: max(1, len(frames) // 24)]])
    if len(stack) < 6:  # not enough motion to tell; don't mask
        return np.full(size[::-1], 255, np.uint8)
    # Median frame-to-frame change: robust to slow lighting drift and the odd passing car.
    diff = np.median(np.abs(np.diff(stack, axis=0)), axis=0)
    still = median_filter(diff, size=5) < 2.5
    return _to_keep_mask(still, _body_region(cam, *still.shape), size)


def mover_masks(images: list[Path]):
    """Yield (image, mask) where moving-capable objects are blacked out (needs ultralytics)."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit("--mask-movers needs: uv sync --extra movers") from e
    model = YOLO("yolo11n-seg.pt")
    for img in images:
        res = model.predict(str(img), verbose=False, retina_masks=True)[0]
        h, w = res.orig_shape
        m = np.full((h, w), 255, np.uint8)
        if res.masks is not None:
            for cls, mk in zip(res.boxes.cls.tolist(), res.masks.data.cpu().numpy(), strict=False):
                if int(cls) in MOVER_CLASSES:
                    m[mk > 0.5] = 0
        yield img, m


def write_masks(out: Path, cams: list[str], movers: bool, prebuilt: Path | None) -> None:
    for cam in cams:
        frames = sorted((out / "images" / cam).glob("*.jpg"))
        base = ego_mask(frames, cam, prebuilt)
        md = out / "masks" / cam
        md.mkdir(parents=True, exist_ok=True)
        pairs = mover_masks(frames) if movers else ((f, None) for f in frames)
        for f, mv in pairs:
            m = base if mv is None else np.minimum(base, mv)
            Image.fromarray(m).save(md / f"{f.name}.png")


def write_pairs(out: Path, cams: list[str], same_k: int = 5, cross_k: int = 8, fps: float = 3.0) -> int:
    """Match list: each frame with the next `same_k` frames of its camera and the neighbouring cameras'
    frames within `cross_k`. The windows are tuned at 3 fps and scaled by fps / 3, so they span the
    same time (and road distance) at any --fps."""
    same_k = max(1, round(same_k * fps / 3))
    cross_k = max(1, round(cross_k * fps / 3))
    nbrs = neighbours(cams)
    if not ({"left_pillar", "right_pillar"} & set(cams)):
        cross_k *= 2
    n = {c: len(list((out / "images" / c).glob("*.jpg"))) for c in cams}
    pairs: set[tuple[str, str]] = set()

    def add(a: str, b: str) -> None:
        if a != b:
            pairs.add((a, b) if a < b else (b, a))

    for c in cams:
        for t in range(n[c]):
            me = f"{c}/{t:05d}.jpg"
            for dt in range(1, same_k + 1):
                if t + dt < n[c]:
                    add(me, f"{c}/{t + dt:05d}.jpg")
            for nb in nbrs[c]:
                for t2 in range(max(0, t - cross_k), min(n[nb], t + cross_k + 1)):
                    add(me, f"{nb}/{t2:05d}.jpg")
    (out / "pairs.txt").write_text("\n".join(f"{a} {b}" for a, b in sorted(pairs)) + "\n")
    return len(pairs)


def _yaw_R(deg: float) -> np.ndarray:
    """Rotation taking a vector from the front-camera frame into a camera yawed by `deg` (right = +)."""
    th = np.radians(deg)
    return np.array([[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]])


def write_rig_config(out: Path, cams: list[str]) -> None:
    """COLMAP rig prior. The rig frame is the reference camera's frame (front if present, else the
    first camera), so offsets in RIG (front-camera frame) are rotated into it before use."""
    ref = "front" if "front" in cams else cams[0]
    yaw0, pos0 = RIG[ref][0], np.array(RIG[ref][1])
    R_ref = _yaw_R(yaw0)
    entries = []
    for cam in cams:
        yaw, pos = RIG[cam]
        th = np.radians(yaw - yaw0)
        e = {"image_prefix": f"{cam}/"}
        if cam == ref:
            e["ref_sensor"] = True
        else:
            # x_cam = R @ x_rig + t, with the camera centre c (in the rig frame) mapping to 0: t = -R @ c
            R = _yaw_R(yaw - yaw0)
            centre = R_ref @ (np.array(pos) - pos0)
            e["cam_from_rig_rotation"] = [float(np.cos(-th / 2)), 0.0, float(np.sin(-th / 2)), 0.0]
            e["cam_from_rig_translation"] = (-R @ centre).round(4).tolist()
        entries.append(e)
    (out / "rig_config.json").write_text(json.dumps([{"cameras": entries}], indent=1))


def _clip_time(ts: str) -> _dt.datetime | None:
    try:
        return _dt.datetime.strptime(ts, "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def resolve_clips(
    clips: list[dict], clip_ids: str | list[str], start: float, dur: float, stitch: bool = False
) -> list[dict]:
    """Resolve one or more clip IDs/timestamps, optionally chaining consecutive clips when `stitch=True`."""
    tokens = [clip_ids] if isinstance(clip_ids, str) else list(clip_ids)
    flat = [tok.strip() for item in tokens for tok in item.split(",") if tok.strip()]
    if not flat:
        raise SystemExit("pass at least one clip id or timestamp")
    selected: list[dict] = []
    for cid in flat:
        clip = next((c for c in clips if c["id"] == cid or c["timestamp"] == cid), None)
        if not clip:
            raise SystemExit(f"clip {cid!r} not in index; run `otrv list` to see clip ids")
        selected.append(clip)
    if stitch and len(selected) == 1:
        total = selected[0].get("seconds") or 60.0
        while total < start + dur - 0.5:
            prev = selected[-1]
            t_prev = _clip_time(prev["timestamp"])
            prev_dur = prev.get("seconds")
            if t_prev is None or not prev_dur:
                break
            expected = t_prev + _dt.timedelta(seconds=float(prev_dur))
            nxt = None
            best_gap = 5.0
            for c in clips:
                if c in selected or c.get("kind") != prev.get("kind"):
                    continue
                tc = _clip_time(c["timestamp"])
                if tc is None:
                    continue
                gap = abs((tc - expected).total_seconds())
                if gap <= best_gap:
                    best_gap, nxt = gap, c
            if nxt is None:
                break
            selected.append(nxt)
            total += nxt.get("seconds") or 60.0
    return selected


def _concat_mp4s(paths: list[Path], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lst = out_path.with_suffix(".txt")
    lines = []
    for p in paths:
        escaped = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    lst.write_text("\n".join(lines) + "\n")
    ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_path))


def _stitch_telemetry(front_paths: list[Path], start: float, dur: float, min_dt: float = 0.1) -> list[dict]:
    """Extract and concatenate SEI telemetry across consecutive front-camera clips with continuous times."""
    merged: list[dict] = []
    offset = 0.0
    last = -1.0
    for p in front_paths:
        rows = sei.extract(str(p))
        fps = video_fps(str(p))
        clip_dur = (rows[-1]["frame_seq_no"] - rows[0]["frame_seq_no"] + 1) / fps if rows else 0.0
        if rows:
            seq0 = rows[0]["frame_seq_no"]
            for r in rows:
                t = offset + (r["frame_seq_no"] - seq0) / fps - start
                if 0 <= t <= dur and t - last >= min_dt - 1e-9:
                    last = t
                    merged.append(
                        {
                            "t": round(t, 3),
                            "mph": round(r.get("vehicle_speed_mps", 0) * 2.23694, 1),
                            "lat": r.get("latitude_deg"),
                            "lon": r.get("longitude_deg"),
                            "heading": r.get("heading_deg"),
                            "steer": r.get("steering_wheel_angle"),
                            "gear": r.get("gear"),
                            "autopilot": r.get("autopilot"),
                            "brake": r.get("brake_applied", False),
                            "blinkL": r.get("blinker_on_left", False),
                            "blinkR": r.get("blinker_on_right", False),
                        }
                    )
        if clip_dur <= 0:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                capture_output=True,
                text=True,
            )
            try:
                clip_dur = float(r.stdout.strip())
            except ValueError:
                clip_dur = 0.0
        offset += clip_dur
    return merged


def stitch_clips(selected: list[dict], out: Path) -> tuple[dict[str, str], list[Path]]:
    """Return `(cams_dict, front_sources)`. When multiple clips are selected, concatenate each shared
    camera's MP4s via stream-copy into `out/_stitch/`."""
    if len(selected) == 1:
        cams = {c: p for c, p in selected[0]["cams"].items() if c in CAMS}
        front = [Path(cams["front"])] if "front" in cams else []
        return cams, front
    common = [c for c in CAMS if all(c in cl["cams"] for cl in selected)]
    if not common:
        raise SystemExit("selected clips share no common cameras to stitch")
    stitch_dir = out / "_stitch"
    cams: dict[str, str] = {}
    for c in common:
        dest = stitch_dir / f"{c}.mp4"
        _concat_mp4s([Path(cl["cams"][c]) for cl in selected], dest)
        cams[c] = str(dest)
    front_sources = [Path(cl["cams"]["front"]) for cl in selected] if "front" in common else []
    return cams, front_sources


def write_viewer_assets(
    cams: dict, out: Path, start: float, dur: float, stitched_tel: list[dict] | None = None
) -> None:
    vd = out / "viewer" / "cams"
    vd.mkdir(parents=True, exist_ok=True)
    for cam, path in cams.items():
        ff(
            "-ss",
            str(start),
            "-t",
            str(dur),
            "-i",
            path,
            "-an",
            "-vf",
            "scale=640:-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(vd / f"{cam}.mp4"),
        )

    if stitched_tel is not None:
        tel = stitched_tel
    else:
        rows = sei.extract(cams["front"]) if "front" in cams else []
        tel = telemetry(rows, video_fps(cams["front"]), start, dur) if rows else []
    (out / "viewer" / "telemetry.json").write_text(json.dumps(tel))
    print(f"telemetry: {len(tel)} samples" if tel else "telemetry: none in this clip (needs fw 2025.44.25+)")


def telemetry(rows: list[dict], fps: float, start: float, dur: float, min_dt: float = 0.1) -> list[dict]:
    """SEI rows (one per video frame) -> window-relative samples at most every `min_dt` seconds.
    `t` is exact (frame_seq_no / fps), so consumers must integrate over `t`, not assume a sample rate."""
    tel: list[dict] = []
    if not rows:
        return tel
    seq0 = rows[0]["frame_seq_no"]
    last = -1.0
    for r in rows:
        t = (r["frame_seq_no"] - seq0) / fps - start
        if 0 <= t <= dur and t - last >= min_dt - 1e-9:
            last = t
            tel.append(
                {
                    "t": round(t, 3),
                    "mph": round(r.get("vehicle_speed_mps", 0) * 2.23694, 1),
                    "lat": r.get("latitude_deg"),
                    "lon": r.get("longitude_deg"),
                    "heading": r.get("heading_deg"),
                    "steer": r.get("steering_wheel_angle"),
                    "gear": r.get("gear"),
                    "autopilot": r.get("autopilot"),
                    "brake": r.get("brake_applied", False),
                    "blinkL": r.get("blinker_on_left", False),
                    "blinkR": r.get("blinker_on_right", False),
                }
            )
    return tel


def check_window(clip: dict, start: float, dur: float, slack: float = 0.5) -> None:
    """Fail before doing any work if the requested window doesn't fit inside the clip."""
    if start < 0 or dur <= 0:
        raise SystemExit(f"--start must be >= 0 and --dur > 0 (got --start {start:g} --dur {dur:g})")
    seconds = clip.get("seconds")
    if not seconds:
        return  # length unknown (no front camera, or ffprobe failed at ingest)
    if start >= seconds:
        raise SystemExit(
            f"--start {start:g}s is past the end of clip {clip['id']} ({seconds:g}s long). "
            f"Pick --start between 0 and {max(0, int(seconds) - 1)}."
        )
    if start + dur > seconds + slack:
        raise SystemExit(
            f"--start {start:g} + --dur {dur:g} = {start + dur:g}s runs past the end of clip {clip['id']} "
            f"({seconds:g}s long). Use --dur {int(seconds - start)} or an earlier --start."
        )


def ego_mask_summary(egodir: Path, cams: list[str]) -> str:
    """Which cameras get a prebuilt mask (egomask/<cam>.png exists) and which fall back to a guess."""
    built = [c for c in cams if (egodir / f"{c}.png").exists()]
    guessed = [c for c in cams if c not in built]
    parts = [f"prebuilt for {', '.join(built)}"] if built else []
    if guessed:
        parts.append(f"guessed from the window for {', '.join(guessed)} (run `otrv egomask` for better)")
    return "ego mask: " + "; ".join(parts)


# Everything prep and the steps after it write. Re-prepping a name invalidates all of it: a new window
# with an old dense/ or splat would let `otrv bench` score (and `otrv view` show) the previous run.
STALE_DIRS = (
    "images",
    "instances",
    "masks",
    "sky",
    "viewer/cams",
    "viewer/road",
    "viewer/traffic",
    "viewer/backdrop",
    "sparse",
    "dense",
    "dense_base",
    "splat",
    "nvs",
    "_maskimgs",
    "_maskdense",
    "_stitch",
    "visloc",
    "visloc_in",
)
STALE_FILES = (
    "colmap.db",
    "colmap.db-shm",
    "colmap.db-wal",
    "colmap.db-journal",
    "matched.json",
    "eval.json",
    "viewer/road.json",
    "viewer/georef.json",
    hw4.CLOCK,
    "exposures.csv",
    "calibration.json",
    "viewer/traffic.json",
    "viewer/backdrop.json",
    "sky.json",
    "viewer/collision.json",
    "recon_args.json",
    "gps_priors.json",
    "timings.json",
    "metrics.json",
    "clean.json",
    "viewer/scene_raw.ply",
    "meta.json",
    "pairs.txt",
    "rig_config.json",
    "viewer/scene.ply",
    "viewer/path.json",
    "viewer/telemetry.json",
)


def clear_stale(out: Path) -> None:
    for d in STALE_DIRS:
        shutil.rmtree(out / d, ignore_errors=True)
    for f in STALE_FILES:
        (out / f).unlink(missing_ok=True)


def run(
    index: str,
    clip_id: str | list[str],
    name: str,
    start: float,
    dur: float,
    fps: float,
    width: int,
    movers: bool,
    workdir: str = "work",
    sky_model: bool = False,
    stitch: bool = False,
) -> Path:
    clips = json.loads(Path(index).read_text())
    selected = resolve_clips(clips, clip_id, start, dur, stitch=stitch)
    requested_start = start
    seconds = sum(c["seconds"] for c in selected) if all(c.get("seconds") for c in selected) else None
    combined = {"id": "+".join(c["id"] for c in selected), "seconds": seconds}
    check_window(combined, start, dur)
    if movers and importlib.util.find_spec("ultralytics") is None:  # fail before any (slow) extraction
        raise SystemExit("--mask-movers needs ultralytics: run `uv sync --extra movers` (~1 GB PyTorch download)")
    if sky_model and importlib.util.find_spec("transformers") is None:
        raise SystemExit("--sky-model needs transformers: run `uv sync --extra quality` (~1 GB PyTorch download)")
    if not np.isfinite(fps) or fps <= 0 or width <= 0:
        raise SystemExit("--fps and --width must be positive")
    clock = hw4.window(Path(index), selected, start, dur, fps)
    out = Path(workdir) / name
    out.mkdir(parents=True, exist_ok=True)
    clear_stale(out)
    cams, front_sources = stitch_clips(selected, out)
    try:
        clip_label = f"{len(selected)} clips, " if len(selected) > 1 else ""
        print(f"[{name}] {clip_label}{len(cams)} cams, {start}s +{dur}s @ {fps} fps")
        if clock:
            extract_frames(cams, out, start, dur, fps, width, step=clock["step"])
        else:
            extract_frames(cams, out, start, dur, fps, width)
        start, fade = drop_fades(out, list(cams), start, fps)
        counts = {c: len(list((out / "images" / c).glob("*.jpg"))) for c in cams}
        if not counts or min(counts.values()) == 0:
            empty = [c for c, n in counts.items() if n == 0]
            raise SystemExit(f"ffmpeg extracted no frames for {', '.join(empty) or 'any camera'}; check --start/--dur")
        if clock:
            if len(set(counts.values())) > 1:
                raise SystemExit("different synchronized frame counts after extraction")
            # A final six-Hz sample may represent fewer than six source frames.
            actual_dur = hw4.save_window(out, clock, fade, min(counts.values()))
        else:
            actual_dur = round(min(counts.values()) / fps, 3)
        egodir = Path(index).parent / "egomask"
        print(ego_mask_summary(egodir, list(cams)))
        write_masks(out, list(cams), movers, egodir)
        sky.write(out, list(cams), sky_model)
        print(f"pairs: {write_pairs(out, list(cams), fps=fps)}")
        write_rig_config(out, list(cams))
        if clock:
            # Compact playback does not include dropped sequence numbers earlier in the clip.
            samples = json.loads((out / hw4.CLOCK).read_text())["frames"]
            by_seq = {r["frame_seq_no"]: r for p in front_sources for r in sei.extract(p)}
            tel = telemetry([by_seq[s["seq"]] for s in samples], clock["fps"], 0, actual_dur, min_dt=0)
            for s, row in zip(samples, tel, strict=True):
                row["relativeHeading"] = s["yaw"]
                row["seq"] = s["seq"]
                row["mph"] = round(s["speed"] * 2.23694, 5)
            write_viewer_assets(cams, out, start, actual_dur, stitched_tel=tel)
        elif len(selected) > 1:
            tel = _stitch_telemetry(front_sources, start, actual_dur) if front_sources else []
            write_viewer_assets(cams, out, start, actual_dur, stitched_tel=tel)
        else:
            write_viewer_assets(cams, out, start, actual_dur)
    finally:
        shutil.rmtree(out / "_stitch", ignore_errors=True)
    (out / "meta.json").write_text(
        json.dumps(
            {
                "clip": selected[0]["id"],
                "clips": [c["id"] for c in selected],
                "timestamp": selected[0]["timestamp"],
                "start": start,
                "requested_start": requested_start,
                "dur": actual_dur,
                "requested_dur": dur,
                "fps": fps,
                "frames": counts,
                "cams": list(cams),
                "width": width,
                "sky_model": sky_model,
                "mask_movers": movers,
                "eval_times": holdout.eval_times(actual_dur),
                "fade": fade,
            },
            indent=1,
        )
    )
    return out
