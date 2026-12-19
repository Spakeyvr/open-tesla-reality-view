"""Camera observations for metric tracks. Preserve clipped silhouettes, including partial handoffs."""

from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .recording import CAMS, Reader, Recording

CAR_CLASSES = (2, 5, 7)
ROAD_USERS = (0, 1, 2, 3, 5, 7)


@dataclass
class Observation:
    index: int
    camera: str
    label: int
    score: float
    box: np.ndarray
    shape: tuple[int, int]
    color: np.ndarray
    mask_png: bytes

    def mask(self):
        import cv2

        return cv2.imdecode(np.frombuffer(self.mask_png, np.uint8), cv2.IMREAD_GRAYSCALE)

    def xy(self, margin=0):
        """Tight mask crop in analysis pixels, returned as x0,y0,x1,y1."""
        return np.maximum(0, self.box[:2].astype(int) - margin), np.minimum(
            self.shape, np.ceil(self.box[2:]).astype(int) + margin
        )


def store_results(archive, images, local, results):
    import cv2

    for image, i, res in zip(images, local, results, strict=True):
        h, w = image.shape[:2]
        boxes = []
        if res.masks is not None:
            data = res.boxes.data.cpu().numpy()
            masks = res.masks.data.cpu().numpy()
            for box, mask in zip(data, masks, strict=True):
                x0, y0, x1, y1 = box[:4].clip(min=0)
                if x1 - x0 < 5 or y1 - y0 < 5:
                    continue
                x, y = int(x0), int(y0)
                x2, y2 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
                crop = (mask[y:y2, x:x2] > 0.5).astype("uint8") * 255
                if cv2.countNonZero(crop) < 16:
                    continue
                # A broad robust colour description survives exposure changes and side-to-rear turns.
                pixels = image[y:y2, x:x2][crop > 0]
                color = np.percentile(pixels[:: max(1, len(pixels) // 1800)], [35, 65, 85], axis=0)
                encoded = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 2])[1]
                archive.writestr(f"{i}/{len(boxes)}.png", encoded.tobytes())
                boxes.append(
                    [
                        int(box[-1]),
                        round(float(box[-2]), 5),
                        [float(v) for v in (x0, y0, x1, y1)],
                        color.round(1).tolist(),
                    ]
                )
        archive.writestr(f"{i}.json", json.dumps([w, h, boxes]))


def analyze(stream, indices, cache, predict, size, batch, progress):
    import cv2

    w = min(size, stream.size[0])
    h = round(w * stream.size[1] / stream.size[0])
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp, Reader() as reader:
        draft = Path(tmp) / "masks.zip"
        with zipfile.ZipFile(draft, "w") as archive:
            for n in range(0, len(indices), batch):
                local = indices[n : n + batch]
                frames = [cv2.resize(reader.frame(stream, i), (w, h), interpolation=cv2.INTER_AREA) for i in local]
                store_results(archive, frames, local, predict(frames))
                if n % (batch * 50) == 0:
                    print(f"  {n + len(local)}/{len(indices)}", flush=True)
                if n % (batch * 10) == 0:
                    progress((n + len(local)) / len(indices))
        draft.replace(cache)


def observe(
    recording: Recording,
    span: range,
    weights: Path,
    cache: Path,
    *,
    hz=12,
    size=1024,
    batch=4,
    device=None,
    progress=lambda fraction, camera: None,
) -> list[Observation]:
    """Cache per source stream, never per drive name. Reuse an analysis for any subwindow."""
    if not weights.is_file():
        raise ValueError(f"missing local segmentation weights {weights}")
    if batch < 1 or size < 128 or hz <= 0:
        raise ValueError("use a positive analysis rate and batch and at least 128 px")
    with weights.open("rb") as f:
        version = hashlib.file_digest(f, "sha256").hexdigest()
    model = None

    def run(images):
        nonlocal model
        if model is None:
            from ultralytics import YOLO

            model = YOLO(str(weights))
        return model.predict(
            images, device=device, imgsz=size, classes=list(ROAD_USERS), verbose=False, conf=0.18, retina_masks=True
        )

    observations = []
    clips = [
        clip
        for clip in recording.clips
        if clip.first < span.stop and clip.first + len(clip.lookup["front"]) > span.start
    ]
    streams = sum(len(clip.streams) for clip in clips)
    count = 0
    for clip in clips:
        for camera in CAMS:
            if camera not in clip.streams:
                continue
            stream = clip.streams[camera]
            step = max(1, round(float(stream.fps) / hz))
            indices = list(range(0, len(stream.pts), step))
            if indices[-1] != len(stream.pts) - 1:
                indices.append(len(stream.pts) - 1)
            key = hashlib.sha256(f"v1/{stream.digest}/{step}/{size}/{version}".encode()).hexdigest()
            path = cache / "instances" / f"{key}.zip"
            if not path.exists():
                print(f"{clip.stamp} {camera} • measuring silhouettes", flush=True)

                def report(fraction, position=count, cam=camera):
                    progress((position + fraction) / streams, cam)

                analyze(stream, indices, path, run, size, batch, report)
            hits = clip.lookup[camera]
            with zipfile.ZipFile(path) as archive:
                for i in indices:
                    match = np.flatnonzero(hits == i)
                    if not match.size:
                        continue
                    idx = clip.first + int(match[0])
                    if idx not in span:
                        continue
                    w, h, rows = json.loads(archive.read(f"{i}.json"))
                    for j, (label, score, box, color) in enumerate(rows):
                        observations.append(
                            Observation(
                                idx,
                                camera,
                                label,
                                score,
                                np.array(box),
                                (w, h),
                                np.array(color),
                                archive.read(f"{i}/{j}.png"),
                            )
                        )
            count += 1
            progress(count / streams, camera)
    return sorted(observations, key=lambda x: x.index)
