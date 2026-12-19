"""Print the reproducible HW4 recipe, or execute it sequentially with --run.

Run from a separate build directory after installing the fork and importing the sample.
Only use this recipe with the matching synchronized drive. Annotations, camera masks
and scene offsets refer to that particular recording.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE / "hw4-drive.json"
WORK = Path("work")


def recipe(data, weights, dest, device, threads):
    plan = json.loads(PLAN.read_text())["chapters"]
    passes = HERE / "hw4-passing.json"
    follow = json.loads(passes.read_text())["segments"]
    rig = WORK / "detail/calibration.json"

    def prepare(name, clip, start, count, width=960):
        yield (
            "prep",
            clip,
            "--data",
            data,
            "--name",
            name,
            "--start",
            start,
            "--dur",
            count / 36,
            "--fps",
            6,
            "--width",
            width,
        )
        yield (
            "segment",
            name,
            "--weights",
            weights,
            "--device",
            device,
            "--size",
            width,
            "--batch",
            4 if width == 1152 else 3,
        )

    def train(name):
        fixed = [] if name == "detail" else ["--fixed-rig", rig]
        yield ("calibrate", name, "--threads", threads, *fixed)
        steps, cap = 9000, 560000
        if name in ("detail", "crossing"):
            steps, cap = 15000, 640000
        elif name == "road03a":
            steps, cap = 7500, 510000
        yield (
            "recon",
            name,
            "--skip-sfm",
            "--steps",
            steps,
            "--max-splats",
            cap,
            "--checkpoint-steps",
            1500,
            "--sky",
            "ignore",
        )
        if name != "road01c":
            density = {"detail": 56, "crossing": 48, "road01b": 42, "road03a": 42}.get(name, 36)
            yield ("surface", name, "--ppm", density, "--half-width", 10)
            yield ("backdrop", name, "--wide")
            yield ("bench", name)

    for row in plan:
        name = row["name"]
        if name == "signal":
            # Use two motion baselines. Reinsert the true camera footage during the stop.
            yield from prepare("road01c", row["clip"], 32, 630)
            yield from train("road01c")
            yield from prepare("road02a", "2000-01-01_12-01-00", 12.5, 702)
            yield (
                "hold",
                "road01c",
                "--data",
                data,
                "--name",
                "stop",
                "--frames",
                829,
                "--weights",
                weights,
                "--device",
                device,
            )
            bridge = ("crossing", "road01c", "road02a", "--held", "stop", "--data", data)
            yield (*bridge, "--name", "crossing")
            yield from train("crossing")
            yield (*bridge, "--restore", "crossing", "--name", name)
        else:
            yield from prepare(name, row["clip"], row["start"], row["n"], 1152 if name == "detail" else 960)
            yield from train(name)
        traffic = ["traffic", name]
        if name == "detail":
            traffic.extend(["--truck", HERE / "hw4-turn.json"])
        if name in follow:
            traffic.extend(["--passing", passes])
        if name == "signal":
            traffic.extend(["--queue", HERE / "hw4-queue.json"])
        yield tuple(traffic)
        panels = {"detail": "hw4-junction.json", "signal": "hw4-lights.json", "road05b": "hw4-through.json"}
        if name in panels:
            yield ("signals", name, "--data", data, "--panels", HERE / panels[name])
        start = (row["showFrom"] - row["globalIndex"]) / 36
        end = (row["showUntil"] - row["globalIndex"]) / 36
        yield (
            "render",
            name,
            "--single-pass",
            "--cam",
            "chase",
            "--size",
            "1920x1080",
            "--fps",
            36,
            "--start",
            start,
            "--end",
            end,
            "--out",
            WORK / "rendered" / f"{name}.mp4",
        )
    yield (
        "drive",
        "--plan",
        PLAN,
        "--data",
        data,
        "--movies",
        WORK / "rendered",
        "--feeds",
        WORK / "feeds",
        "--out",
        dest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hw4"))
    parser.add_argument("--weights", type=Path, default=WORK / "models/yolo26x-seg.pt")
    parser.add_argument("--out", type=Path, default=Path("HW4 Drive"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--run", action="store_true", help="run the printed recipe instead of just listing it")
    args = parser.parse_args()
    commands = [list(map(str, step)) for step in recipe(args.data, args.weights, args.out, args.device, args.threads)]
    if not args.run:
        for step in commands:
            print(shlex.join(["otrv", *step]))
        return

    from tsplat import hw4, playback

    clock = args.data / hw4.CLOCK
    if not args.weights.is_file() or not clock.is_file():
        raise SystemExit("import the synchronized archive and supply the local segmentation weights first")
    rows = json.loads(clock.read_text())
    if (
        rows["fps"] != 36
        or len(rows["frames"]) != 10655
        or rows["frames"][0]["seq"] != 31
        or rows["frames"][-1]["seq"] != 10825
        or len(rows["gaps"]) != 7
    ):
        raise SystemExit("this recipe only covers the documented HW4 sample")
    # Keep a log outside the scene directories. The recipe never takes over a
    # run made by a different invocation, or calls prep again on existing work.
    log = WORK / ".hw4-progress.json"
    signature = {
        "clock": playback.identity(clock),
        "sources": playback.reconstruction_sources(args.data, rows["frames"]),
        "weights": playback.identity(args.weights),
        "examples": {f.name: playback.identity(f) for f in HERE.glob("hw4-*.json")},
        "commands": commands,
    }
    if log.exists():
        saved = json.loads(log.read_text())
        if saved["input"] != signature:
            raise SystemExit("the recipe or sources changed. Use a fresh build directory.")
        done = saved["done"]
    else:
        done = 0
        names = [cmd[cmd.index("--name") + 1] for cmd in commands if "--name" in cmd]
        if any((WORK / name).exists() for name in names) or (WORK / "rendered").exists() or args.out.exists():
            raise SystemExit("existing work found. Run the recipe in a clean build directory.")
        WORK.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps({"input": signature, "done": 0}))
    for i, step in enumerate(commands[done:], done):
        print(f"[{i + 1}/{len(commands)}] {shlex.join(['otrv', *step])}", flush=True)
        if step[0] == "prep" and (WORK / step[step.index("--name") + 1]).exists():
            raise SystemExit("preserve or move the interrupted preparation directory before resuming")
        proc = subprocess.run([sys.executable, "-m", "tsplat", *step])
        if proc.returncode:
            raise SystemExit(130 if proc.returncode == -2 else proc.returncode)
        tmp = log.with_suffix(".tmp")
        tmp.write_text(json.dumps({"input": signature, "done": i + 1}))
        tmp.replace(log)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Completed steps have been saved.", file=sys.stderr)
        sys.exit(130)
