"""Create the parity fixture used by web/tests/model.test.ts.

Letterboxes one validation image exactly as the browser does, saves the raw
RGB pixels, and records what Ultralytics itself detects on the same image.
The web test runs the ONNX model in Node and checks the counts match.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "web/public/samples/lot-e.jpg"
OUT = ROOT / "web/tests/fixtures"


def letterbox(img, size=640):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    px, py = max(0, round((size - nw) / 2 - 0.1)), max(0, round((size - nh) / 2 - 0.1))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, dict(scale=scale, padX=px, padY=py, width=w, height=h)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(IMG))
    boxed, meta = letterbox(bgr)
    (OUT / "lot-e.rgb").write_bytes(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB).tobytes())

    model = YOLO(str(ROOT / "models/parking-yolov8n.pt"))
    r = model.predict(str(IMG), conf=0.35, iou=0.6, agnostic_nms=True, verbose=False)[0]
    cls = r.boxes.cls.int().tolist()
    meta["expected"] = {"free": cls.count(0), "occupied": cls.count(1)}
    (OUT / "lot-e.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
