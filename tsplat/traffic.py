"""Frame-aligned instance masks for static scene reconstruction and moving traffic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .prep import MOVER_CLASSES


def segment(work: Path, weights: Path, device: str | None = None, size: int = 1024, batch: int = 4) -> None:
    """Store one compact label image + detections per sampled frame. Zero is background."""
    if not weights.is_file():
        raise SystemExit(f"missing local segmentation weights: {weights}")
    if batch <= 0 or size <= 0:
        raise SystemExit("use a positive batch size and resolution")
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit("traffic segmentation needs the movers extra") from e
    model = YOLO(str(weights))
    opts = dict(device=device, imgsz=size, classes=sorted(MOVER_CLASSES), conf=0.22, verbose=False, retina_masks=True)
    for cam in json.loads((work / "meta.json").read_text())["cams"]:
        dest = work / "instances" / cam
        dest.mkdir(parents=True, exist_ok=True)
        frames = sorted((work / "images" / cam).glob("*.jpg"))
        detections = {}
        for start in range(0, len(frames), batch):
            files = frames[start : start + batch]
            results = model.predict([str(f) for f in files], **opts)
            for path, result in zip(files, results, strict=True):
                labels = np.zeros(result.orig_shape, np.uint16)
                objects = []
                if result.masks is not None:
                    masks = result.masks.data.cpu().numpy()
                    for i, (box, mask) in enumerate(zip(result.boxes.data.tolist(), masks, strict=True), 1):
                        keep = (mask > 0.5) & (labels == 0)
                        if not keep.any():
                            continue
                        labels[keep] = i
                        objects.append(
                            {
                                "id": i,
                                "box": [round(x, 2) for x in box[:4]],
                                "score": round(box[-2], 4),
                                "class": result.names[int(box[-1])],
                            }
                        )
                Image.fromarray(labels).save(dest / f"{path.stem}.png")
                detections[path.stem] = objects
            if (start + batch) % 40 == 0:
                print(f"{cam} {min(start + batch, len(frames))}/{len(frames)}", flush=True)
        (dest / "detections.json").write_text(json.dumps(detections))
        print(f"{cam}: {sum(map(len, detections.values()))} detections", flush=True)


def mask_instances(work: Path, margin: int = 4) -> None:
    """Combine the ego masks with an expanded exclusion around each detection."""
    if margin < 0:
        raise ValueError("the mask margin must be nonnegative")
    for p in (work / "masks").glob("*/*.jpg.png"):
        labels = np.asarray(Image.open(work / "instances" / p.parent.name / p.name.replace(".jpg.png", ".png")))
        excluded = ndimage.maximum_filter(labels > 0, size=2 * margin + 1)
        mask = np.array(Image.open(p).convert("L"))
        mask[excluded] = 0
        Image.fromarray(mask).save(p)
