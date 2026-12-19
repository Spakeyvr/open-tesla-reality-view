"""One static reconstruction of both sides of a stop, keeping true playback time separate."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import drive, hw4, ingest, prep


def read(folder, file):
    return json.loads((folder / file).read_text())


def layout(approach, departure, held):
    """Match the first departure sample after the extended stop by source index."""
    a, d, h = [read(p, hw4.CLOCK) for p in (approach, departure, held)]
    meta = read(approach, "meta.json")
    step = h["step"]
    if any((v["fps"], v["step"]) != (h["fps"], step) for v in (a, d)):
        raise SystemExit("the three runs need the same camera and playback rates")
    for p in (held, departure):
        other = read(p, "meta.json")
        if any(other[k] != meta[k] for k in ("cams", "fps", "width", "mask_movers")):
            raise SystemExit("use the same image geometry and segmentation for all runs")
    if set(meta["cams"]) != set(ingest.CAMS) or not meta["mask_movers"]:
        raise SystemExit("segment the six-camera runs first")
    n = len(a["frames"])
    if n % step or h["frames"][:n] != a["frames"] or len(h["frames"]) <= n:
        raise SystemExit("the extended stop must begin with the approach")
    drive.stopped_window(h, a, len(h["frames"]) - n)
    last = h["frames"][-1]
    skip = next((i + 1 for i, r in enumerate(d["frames"]) if r == last), None)
    if skip is None or skip % step or skip >= len(d["frames"]):
        raise SystemExit("end the hold exactly one frame before a prepared departure exposure")
    first = d["frames"][skip]
    if abs(first["speed"]) > 0.03 or abs(first["yaw"] - last["yaw"]) > 0.2 or first["seq"] != last["seq"] + 1:
        raise SystemExit("the departure needs to begin at the same stop")
    return meta, a, d, h, skip


def prepare(approach: Path, departure: Path, held: Path, dest: Path):
    """Use only the two moving windows to train. Never solve a pose from a missing frame."""
    if dest.exists():
        raise SystemExit(f"{dest} already exists")
    meta, a, d, h, skip = layout(approach, departure, held)
    step, hz = h["step"], h["fps"]
    window = {**a, "frames": a["frames"] + d["frames"][skip:]}
    starts = [(approach, 0), (departure, skip // step)]
    n = len(a["frames"]) // step
    count = len(window["frames"][::step])
    meta.update(
        dur=len(window["frames"]) / hz,
        frames=dict.fromkeys(meta["cams"], count),
        clips=list(dict.fromkeys(r["stamp"] for r in window["frames"])),
        stopBridge={"cut": n, "omittedForTraining": len(h["frames"]) - len(a["frames"])},
    )
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        out = stage / "viewer"
        out.mkdir(parents=True)
        for cam in meta["cams"]:
            for folder, ext in [("images", "jpg"), ("masks", "jpg.png"), ("sky", "jpg.png")]:
                target = stage / folder / cam
                target.mkdir(parents=True)
                j = 0
                for source, start in starts:
                    for i in range(start, read(source, "meta.json")["frames"][cam]):
                        shutil.copyfile(source / folder / cam / f"{i:05d}.{ext}", target / f"{j:05d}.{ext}")
                        j += 1
                if j != count:
                    raise SystemExit("the pose clock and sampled images disagree")
        shutil.copyfile(approach / "sky.json", stage / "sky.json")
        prep.write_rig_config(stage, meta["cams"])
        prep.write_pairs(stage, meta["cams"], same_k=2, cross_k=3, fps=meta["fps"])
        (stage / "meta.json").write_text(json.dumps(meta))
        hw4.save_window(stage, window, None, count)
        telemetry = read(approach, "viewer/telemetry.json") + read(departure, "viewer/telemetry.json")[skip:]
        if [r["seq"] for r in telemetry] != [r["seq"] for r in window["frames"]]:
            raise SystemExit("camera timestamps disagree")
        for i, row in enumerate(telemetry):
            row["t"] = round(i / hz, 6)
        (out / "telemetry.json").write_text(json.dumps(telemetry))
        stage.rename(dest)
    print(f"Prepared {count} rig poses on both sides of the stop. Use the restored clock for playback.")


def restore_samples(path, n, omitted, step, hz):
    """Expand only the stationary portion, returning exact image-to-solve and video mappings."""
    solved = path["frames"]
    if not 0 < n < len(solved) or omitted <= 0:
        raise SystemExit("invalid pose count at the stop")
    ids = list(range(n)) + [n - 1] * len(range(0, omitted, step)) + list(range(n, len(solved)))
    starts = list(range(0, n * step + omitted, step)) + [i * step + omitted for i in range(n, len(solved))]
    path["frames"] = [dict(solved[k], t=round(t / hz, 7)) for k, t in zip(ids, starts, strict=True)]
    return ids, starts


def restore(approach: Path, departure: Path, held: Path, trained: Path, dest: Path, data: Path):
    """Install the shared background, reinsert the recorded stop, and track all moving vehicles."""
    from . import actors

    if dest.exists():
        raise SystemExit(f"{dest} already exists")
    meta, a, d, h, skip = layout(approach, departure, held)
    step, hz = h["step"], h["fps"]
    window = {**a, "frames": h["frames"] + d["frames"][skip:]}
    source = read(trained, hw4.CLOCK)
    if source["frames"] != a["frames"] + d["frames"][skip:]:
        raise SystemExit("these exposures do not match the combined reconstruction")
    rows = window["frames"]
    n = len(a["frames"]) // step
    path = read(trained, "viewer/path.json")
    omitted = len(h["frames"]) - len(a["frames"])
    ids, starts = restore_samples(path, n, omitted, step, hz)
    if starts[-1] >= len(rows) or len(rows) - starts[-1] > step:
        raise SystemExit("the restored camera samples disagree with the source")
    path["dur"] = len(rows) / hz
    meta.update(
        dur=path["dur"],
        poseIndices=ids,
        frames=dict.fromkeys(meta["cams"], len(ids)),
        clips=list(dict.fromkeys(r["stamp"] for r in rows)),
    )
    window["sampleIndices"] = starts
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        out = stage / "viewer"
        out.mkdir(parents=True)
        for f in ["scene.ply", "collision.json", "road.json", "backdrop.json"]:
            if (trained / "viewer" / f).is_file():
                shutil.copyfile(trained / "viewer" / f, out / f)
        for folder in ["road", "backdrop"]:
            if (trained / "viewer" / folder).is_dir():
                shutil.copytree(trained / "viewer" / folder, out / folder)
        shutil.copytree(trained / "sparse/0", stage / "sparse/0")
        shutil.copyfile(trained / "calibration.json", stage / "calibration.json")
        (stage / hw4.CLOCK).write_text(json.dumps(window))
        (stage / "meta.json").write_text(json.dumps(meta))
        (out / "path.json").write_text(json.dumps(path))
        (out / "telemetry.json").write_text(json.dumps(drive.read_telemetry(data, rows, hz)))
        for cam in meta["cams"]:
            print(f"Restoring {cam} through the junction", flush=True)
            detected = {}
            for name in ("images", "instances"):
                (stage / name / cam).mkdir(parents=True)
            for root, begin in [(held, 0), (departure, skip // step)]:
                old = read(root, f"instances/{cam}/detections.json")
                for i in range(begin, len(old)):
                    new = f"{len(detected):05d}"
                    detected[new] = old[f"{i:05d}"]
                    for folder, ext in [("images", "jpg"), ("instances", "png")]:
                        shutil.copyfile(root / folder / cam / f"{i:05d}.{ext}", stage / folder / cam / f"{new}.{ext}")
            if len(detected) != len(ids):
                raise SystemExit(f"missing detections for the {cam} camera")
            (stage / "instances" / cam / "detections.json").write_text(json.dumps(detected))
            drive.export_source(data, rows, cam, hz, out / "cams" / f"{cam}.mp4", 640)
        actors.fit(stage, keep_truck=False)
        stage.rename(dest)
    print(f"Restored {len(rows)} recorded instants using {len(source['frames'][::step])} distinct rig poses.")
