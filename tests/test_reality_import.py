import shutil
import stat
import subprocess
import zipfile
from fractions import Fraction

import numpy as np
import pytest

from tsplat.reality import recording as rec

STAMP = "2026-03-30_21-00-00"
FRONT = STAMP + "-front.mp4"
BACK = STAMP + "-back.mp4"


@pytest.fixture
def movie(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("needs FFmpeg")
    path = tmp_path / FRONT
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:r=12:d=1",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            str(path),
        ],
        check=True,
    )
    return path


def test_nested_and_named(movie, tmp_path):
    cache = tmp_path / "cache"
    for folder in ["TeslaCam/SavedClips/event", "__MACOSX", ".Trashes", "cache"]:
        dest = tmp_path / folder
        dest.mkdir(parents=True)
        shutil.copy(movie, dest / FRONT)
        (dest / BACK).write_bytes(b"bad")
    (tmp_path / ("._" + FRONT)).write_bytes(b"bad")
    (tmp_path / "sync.csv").write_bytes(b"bad")
    sibling = movie.with_name(STAMP + "-RIGHT_PILLAR.MP4")
    shutil.copy(movie, sibling)
    other = movie.with_name("2026-03-30_22-00-00-front.mp4")
    shutil.copy(movie, other)
    assert len(rec.discover(sibling, cache)) == 1
    r = rec.open_recording(sibling, cache)
    assert r.meta == [{}] * 12
    assert r.locate(0, "back") == (None, -1)
    assert r.clips[0].sync["right_pillar"] == "local_pts"
    np.testing.assert_array_equal(r.clips[0].lookup["right_pillar"], np.arange(12))
    with pytest.raises(KeyboardInterrupt), rec.Reader() as reader:
        for i in [*range(12), 4, 4]:
            assert reader.frame(*r.locate(i, "front")).shape[:2] == (48, 64)
        raise KeyboardInterrupt
    assert reader.cap is None
    r = rec.open_recording(tmp_path, cache)
    assert list(r.groups()) == [(0, 12), (12, 24)]
    assert np.all(np.diff(r.time) > 0)
    assert len(r.span()) == 24
    (tmp_path / "TeslaCam/SavedClips/event" / FRONT).write_bytes(b"different")
    with pytest.raises(ValueError, match="conflicting"):
        rec.discover(tmp_path, cache)


def test_archive(movie, tmp_path):
    zpath = tmp_path / "Example.ZIP"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(movie, "disk/TeslaCam/RecentClips/" + FRONT)
        for folder in ["__MACOSX", "../test", "/absolute", ".Trash", "C:/test", "..\\test"]:
            z.writestr(folder + "/" + FRONT, b"bad")
        link = zipfile.ZipInfo("disk/TeslaCam/RecentClips/" + BACK)
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(link, "/tmp/example")
    cache = tmp_path / "cache"
    r = rec.open_recording(zpath, cache)
    assert list(r.clips[0].streams) == ["front"]
    path = r.clips[0].streams["front"].path
    path.write_bytes(b"x" * path.stat().st_size)
    rec.discover(zpath, cache)
    assert path.read_bytes() == movie.read_bytes()
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(FRONT, bytes(1024**2))
    with pytest.raises(ValueError, match="implausible"):
        rec.discover(zpath, cache)


def stream(ids, start=0):
    meta = [{"frame_seq_no": i} if i is not None else {} for i in ids]
    return rec.Stream(
        None,
        (64, 48),
        Fraction(10),
        np.arange(len(ids)) * 0.1 + start,
        meta if any(meta) else [],
        rec.sequence(meta, len(ids)),
        "",
    )


def test_sync():
    a = stream([2**32 - 1, 0, 1, 2])
    np.testing.assert_array_equal(rec.align(a, stream([0, 2]))[0], [-1, 0, -1, 1])
    np.testing.assert_array_equal(rec.align(a, stream([5, 6]))[0], [-1] * 4)
    np.testing.assert_array_equal(rec.align(a, stream([None, None], 0.2))[0], [-1, -1, 0, 1])
    np.testing.assert_array_equal(rec.align(a, stream([0, 1, None, 4]))[0], [-1, 0, 1, -1])


def test_rollover_and_donor(monkeypatch, tmp_path):
    groups = [
        (STAMP, {"front": stream([None] * 3), "back": stream([5, 6, 8])}),
        ("2026-03-30_21-00-01", {"front": stream([10, 11])}),
        ("2026-03-30_21-00-02", {"front": stream([0, 1])}),
    ]
    monkeypatch.setattr(rec, "discover", lambda *_: groups)
    monkeypatch.setattr(rec, "probe", lambda s: s)
    r = rec.open_recording(tmp_path, tmp_path)
    assert [row["frame_seq_no"] for row in r.meta] == [5, 6, 8, 10, 11, 0, 1]
    np.testing.assert_allclose(r.time, [0, 0.1, 0.3, 0.5, 0.6, 0.7, 0.8])
    assert list(r.groups()) == [(0, 5), (5, 7)]


def test_packet_positions(tmp_path):
    def nal(i):
        data = bytes([6, 5, 4, 0x42, 0x69, 24, i, 0x80])
        return len(data).to_bytes(4, "big") + data

    path = tmp_path / FRONT
    path.write_bytes(nal(7) + bytes(12) + nal(9))
    rows = rec.packet_metadata(path, [dict(pos=i, size=12) for i in (0, 12, 24)], 4)
    assert [r.get("frame_seq_no") for r in rows] == [7, None, 9]


def test_counter_conflict_and_partial_gap(monkeypatch, tmp_path):
    front = stream([1, 4, None, 6])
    shifted = stream([2, 3, 4, 5])
    assert not rec.recover(front, {"front": front, "back": shifted})[2]
    np.testing.assert_array_equal(rec.align(front, shifted)[0], [-1, 2, -1, -1])
    groups = [(STAMP, {"front": front, "back": shifted})]
    monkeypatch.setattr(rec, "discover", lambda *_: groups)
    monkeypatch.setattr(rec, "probe", lambda s: s)
    r = rec.open_recording(tmp_path, tmp_path)
    np.testing.assert_allclose(r.time, [0, 0.3, 0.4, 0.5])
    assert rec.recover(front, {"back": stream([1, 4, 5, 6])})[2]["frame_seq_no"] == 5


@pytest.mark.parametrize("gapped", [False, True])
def test_long_seek_exact_b_frames(tmp_path, gapped):
    cv2 = pytest.importorskip("cv2")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("needs FFmpeg")
    path = tmp_path / FRONT
    vf = "setpts=PTS+gte(N\\,89)*14" if gapped else "null"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=96x64:r=30:d=12",
            "-vf",
            vf,
            "-fps_mode",
            "vfr",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            "-g",
            "45",
            str(path),
        ],
        check=True,
    )
    s = rec.probe(path)
    assert len(s.pts) == 360
    assert bool(np.max(np.diff(s.pts)) > 0.1) == gapped
    indices = [158, 159, 330, 330, 135, 359]
    expected = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(len(s.pts)):
            assert cap.grab()
            if i in indices:
                ok, expected[i] = cap.retrieve()
                assert ok
    finally:
        cap.release()
    with rec.Reader() as reader:
        for i in indices:
            np.testing.assert_array_equal(reader.frame(s, i), expected[i])
