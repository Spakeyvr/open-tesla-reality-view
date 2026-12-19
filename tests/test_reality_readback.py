"""Exercise ordered raw GPU readback without requiring a GPU or a user's files."""

from http.client import HTTPConnection
from threading import Thread, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from tsplat.reality import export
from tsplat.reality.readback import Frames


def test_frame_receiver_orders_concurrent_posts_and_rejects_reuse(tmp_path):
    pytest.importorskip("cv2")
    reader = Frames((3, 2))
    try:
        server = reader.server(tmp_path)
    except PermissionError:
        pytest.skip("loopback server not permitted")
    with server:
        worker = Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.02))
        worker.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}"

            def post(key, value=0, **kwargs):
                pixels = np.full((2, 3, 4), [value, 20, 30, 255], dtype=np.uint8)
                pixels[0, 0, 1] = 45
                headers = {"Content-Type": "application/octet-stream", "Origin": origin}
                client = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
                try:
                    client.request("POST", key, body=pixels.tobytes(), headers={**headers, **kwargs})
                    response = client.getresponse()
                    response.read()
                    return response.status
                finally:
                    client.close()

            def upload(js, args):
                first, keys = args
                assert first == 12 and len(set(keys)) == 3
                assert post("/unrelated") == 404
                assert post(keys[0], Origin="http://example.invalid") == 403
                assert post(keys[0], Host="localhost") == 403
                assert post(keys[0], **{"Content-Length": "10"}) == 403
                assert post(keys[0], **{"Content-Type": "text/plain"}) == 403
                for index in (2, 0, 1):
                    assert post(keys[index], first + index) == 204
                    assert post(keys[index]) == 404

            results = reader.read(SimpleNamespace(evaluate=upload), 12, 3)
            for i, frame in enumerate(results):
                assert frame.shape == (2, 3, 3)
                assert frame[1, 0].tolist() == [30, 45, 12 + i]
                assert frame[0, 0].tolist() == [30, 20, 12 + i]
            assert not reader.slots and not list(tmp_path.iterdir())
        finally:
            server.shutdown()
            worker.join()


def test_readback_cancellation_clears_all_slots_and_limits_memory():
    reader = Frames((1920, 1080))
    assert 3 <= reader.limit <= 12
    assert reader.limit * reader.length <= 96 * 1024**2
    assert Frames((7680, 4320)).limit == 0
    with pytest.raises(ValueError, match="invalid render batch"):
        reader.read(None, 0, reader.limit + 1)

    def interrupted(js, args):
        assert len(reader.slots) == 2
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        reader.read(SimpleNamespace(evaluate=interrupted), 0, 2)
    assert not reader.slots
    with pytest.raises(ValueError, match="incomplete"):
        reader.read(SimpleNamespace(evaluate=lambda js, args: None), 0, 2)
    assert not reader.slots


def test_partial_batch_keeps_absolute_timing_and_one_encoder_thread():
    owner = current_thread()
    sent, done, workers = [], [], set()

    def batch(first, n):
        assert current_thread() is owner
        return list(range(first, first + n))

    def write(index, frame):
        workers.add(current_thread())
        sent.append((index, frame))

    render = SimpleNamespace(limit=5, batch=batch)
    export._render(range(13, 26), render, 7, write, done.append)
    assert sent == [(i, i - 7) for i in range(13, 26)]
    assert done == [18, 23, 26]
    assert len(workers) == 1 and owner not in workers
    assert not next(iter(workers)).is_alive()

    render.batch = lambda *a: []
    with pytest.raises(ValueError, match="incomplete"):
        export._render(range(5), render, 0, write, done.append)


def test_encoder_failure_is_not_reported_as_progress():
    done = []

    def fail(*args):
        raise OSError("no space")

    render = SimpleNamespace(limit=3, batch=lambda start, n: [1] * n)
    with pytest.raises(OSError, match="no space"):
        export._render(range(9), render, 0, fail, done.append)
    assert not done


def test_lost_batch_slots_use_absolute_indices_without_duplicate_writes():
    reader = Frames((4, 3))
    recovered = []

    def upload(js, args):
        first, keys = args
        for i in (0, 2):
            dest, index = reader.slots.pop(keys[i])
            dest[index] = first + i
        # The third body arrived, but the client never saw its acknowledgement.
        return [[3, 0], [2, 0], [1, 503]]

    def recover(index):
        recovered.append(index)
        return index

    result = reader.read(SimpleNamespace(evaluate=upload), 158, 4, recover)
    assert recovered == [161, 159]
    assert result == [158, 159, 160, 161]
    assert not reader.slots

    def stop(index):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        reader.read(SimpleNamespace(evaluate=upload), 158, 4, stop)
    assert not reader.slots
    with pytest.raises(ValueError, match="transfer failed"):
        reader.read(SimpleNamespace(evaluate=upload), 158, 4)
    assert not reader.slots
