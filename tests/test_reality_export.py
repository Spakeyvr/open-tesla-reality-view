"""Exercise interrupted and resumed exports without any user footage or model downloads."""

import json
import shutil
import subprocess
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat import __main__ as main
from tsplat.reality import cli, export
from tsplat.reality.geometry import Chase


def settings(*flags):
    return main.build_parser().parse_args(["reality", "TeslaCam.zip", *flags])


def test_defaults_and_window():
    args = settings()
    assert cli.validate(args) == Chase(1920, 1080)
    assert args.quality == "auto" and args.steps == 2380
    for mode, budget in (("fast", 2380), ("detail", 15400)):
        explicit = settings("--quality", mode)
        cli.validate(explicit)
        assert explicit.steps == budget
    limited = settings("--steps", "300")
    cli.validate(limited)
    assert limited.quality == "fast" and limited.steps == 300
    args = settings("--quality", "standard", "--start", "0.5", "--duration", "1.25", "--size", "1280x720")
    assert cli.validate(args) == Chase(1280, 720)
    assert args.steps == 8800
    quick = settings("--quality", "refined", "--steps", "300")
    cli.validate(quick)
    assert quick.steps == 300


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--start", "-1"),
        ("--start", "nan"),
        ("--duration", "0"),
        ("--duration", "inf"),
        ("--analysis-hz", "0"),
        ("--analysis-hz", "nan"),
        ("--analysis-size", "127"),
        ("--batch", "0"),
        ("--steps", "0"),
        ("--size", "160x90"),
        ("--size", "8192x4608"),
    ],
)
def test_invalid_options_fail_before_import_and_analysis(flag, value):
    with pytest.raises(ValueError):
        cli.validate(settings(flag, value))


def test_keyboard_interrupt_has_no_traceback(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", interrupted)
    with pytest.raises(SystemExit) as stopped:
        main.main(["reality", "recording.zip"])
    assert stopped.value.code == 130
    assert capsys.readouterr().err.strip() == "Stopped."


def test_output_collision_protection(tmp_path):
    out = tmp_path / "View.mp4"
    args = SimpleNamespace(out=out, compare=tmp_path / "view.MP4")
    with pytest.raises(ValueError, match="different names"):
        cli.outputs(args)
    args.compare = tmp_path / "Pair.mov"
    with pytest.raises(ValueError, match="mp4"):
        cli.outputs(args)
    args.compare = tmp_path / "Pair.mp4"
    assert cli.outputs(args) == {"view.mp4": out, "pair.mp4": args.compare}
    for path in (out, args.compare, out.with_suffix(".json"), out.with_suffix(".world")):
        path.write_bytes(b"keep")
        with pytest.raises(ValueError, match="already exists"):
            cli.outputs(args)
        assert path.read_bytes() == b"keep"
        path.unlink()


def test_probe_rejects_bad_timestamps_even_if_count_and_duration_match(tmp_path, monkeypatch):
    metadata = dict(width=32, height=18, nb_read_packets="3", avg_frame_rate="30/1", time_base="1/600", duration="0.1")
    info = {"streams": [metadata], "packets": [{"pts": 0}, {"pts": 40}, {"pts": 20}]}
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: json.dumps(info))
    args = (tmp_path / "output.mp4", 3, (32, 18), Fraction(30))
    assert export.probe_movie(*args) == metadata
    for invalid in ({"pts": 19}, {"pts": 0}, {"pts": 40}, {}, {"pts": "N/A"}):
        info["packets"][2] = invalid
        with pytest.raises(ValueError, match="timestamps"):
            export.probe_movie(*args)


def test_comparison_preserves_both_aspects_across_source_changes():
    pytest.importorskip("cv2")
    pair = export.Comparison((8, 6), Chase(320, 180))
    view = np.full((180, 320, 3), 123, dtype=np.uint8)
    for h, w in [(60, 80), (100, 100), (90, 160), (60, 80)]:
        front = np.full((h, w, 3), 231, dtype=np.uint8)
        frame = pair.draw(front, view, 61.2)
        assert frame.shape[1::-1] == pair.shape
        np.testing.assert_array_equal(frame[pair.top :, pair.left + pair.gap :], view)
        rows, cols = np.nonzero(frame[pair.top :, : pair.left, 0])
        assert (np.ptp(cols) + 1) / (np.ptp(rows) + 1) == pytest.approx(w / h, abs=0.01)
        assert abs(cols.mean() - (pair.left - 1) / 2) <= 0.5


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg")
@pytest.mark.parametrize("rate", [Fraction(36), Fraction(30000, 1001)])
def test_resume_real_encoder_at_a_trim_with_missing_and_corrupt_parts(tmp_path, rate):
    pytest.importorskip("cv2")
    if "libx264" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True):
        pytest.skip("needs libx264")
    root = tmp_path / "cache space"
    span = range(123, 140)
    chase = Chase(320, 180)
    pair = export.Comparison((200, 125), chase)
    shapes = {"view.mp4": (320, 180), "pair.mp4": pair.shape}
    rec = SimpleNamespace(fps=rate, locate=lambda i, cam: (cam, i))
    real = []
    draws = []

    def frame(cam, i):
        assert cam == "front"
        real.append(i)
        return np.full((125, 200, 3), i, dtype=np.uint8)

    def render(i):
        draws.append(i)
        return np.full((180, 320, 3), i * 7, dtype=np.uint8)

    def stop(i):
        if i >= 130:
            raise KeyboardInterrupt

    def write(path, segment, progress=lambda i: None):
        export.write_part(path, shapes, rec, segment, render, span.start, SimpleNamespace(frame=frame), pair, progress)

    def valid(path, segment):
        return export._finished(path, shapes, rate, len(segment))

    names = ["part-000000123", "part-000000132"]
    first, last = (root / name for name in names)
    a, b = span[:9], span[9:]
    with pytest.raises(KeyboardInterrupt):
        write(first, a, stop)
    assert not valid(first, a)
    assert not list(first.iterdir())
    draws.clear()
    real.clear()
    write(first, a)
    assert valid(first, a)
    assert not valid(first, b)
    write(last, b)
    assert draws == list(range(len(span))) and real == list(span)
    (last / "pair.mp4").write_bytes(b"truncated")
    assert not valid(last, b)
    draws.clear()
    for path, segment in ((first, a), (last, b)):
        if not valid(path, segment):
            write(path, segment)
    assert draws == list(range(len(a), len(span)))
    outputs = {"view.mp4": tmp_path / "My ride.mp4", "pair.mp4": tmp_path / "Comparison.mp4"}
    directory = tmp_path / "staging"
    directory.mkdir()
    (directory / "scene.json").write_text("{}")
    world = tmp_path / "My ride.world"
    world.mkdir()
    with pytest.raises(FileExistsError):
        export.assemble(outputs, names, root, shapes, span, rate, {}, directory)
    assert directory.exists()
    assert not any(path.exists() for path in [*outputs.values(), tmp_path / "My ride.json"])
    world.rmdir()
    export.assemble(outputs, names, root, shapes, span, rate, {}, directory)
    doc = json.loads((tmp_path / "My ride.json").read_text())
    for name, path in outputs.items():
        assert doc["outputs"][name]["sha256"] == export.file_hash(path)
        assert int(doc["outputs"][name]["nb_read_packets"]) == len(span)
    assert (world / "scene.json").is_file() and not directory.exists()
