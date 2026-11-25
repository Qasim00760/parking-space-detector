"""Fine-tune YOLOv8n on the parking dataset, evaluate it and export to ONNX.

    python training/train.py --epochs 100

Writes models/parking-yolov8n.pt, web/public/models/parking-yolov8n.onnx
and reports/metrics.json.
"""

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TRAIN_ARGS = dict(imgsz=640, batch=8, lr0=0.002, patience=30, flipud=0.5, fliplr=0.5,
                  degrees=10, mosaic=1.0, seed=0, deterministic=True, plots=False, verbose=False)


def data_yaml(tmp: Path) -> Path:
    """Ultralytics resolves 'path' relative to the cwd, so write an absolute copy."""
    text = (ROOT / "data/data.yaml").read_text().replace("path: .", f"path: {ROOT / 'data'}")
    out = tmp / "data.yaml"
    out.write_text(text)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    args = p.parse_args()

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    cfg = data_yaml(runs)
    model = YOLO("yolov8n.pt")
    model.train(data=str(cfg), epochs=args.epochs, project=str(runs), name="final", exist_ok=True, **TRAIN_ARGS)

    best = runs / "final/weights/best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models/parking-yolov8n.pt")

    trained = YOLO(str(best))
    val = trained.val(data=str(cfg), split="val", imgsz=640, plots=False, verbose=False)
    metrics = {
        "split": "val (6 images)",
        "instances": sum(len(f.read_text().splitlines()) for f in (ROOT / "data/val/labels").glob("*.txt")),
        "mAP50": round(float(val.box.map50), 3),
        "mAP50_95": round(float(val.box.map), 3),
        "precision": round(float(val.box.mp), 3),
        "recall": round(float(val.box.mr), 3),
        "per_class_mAP50": {trained.names[i]: round(float(v), 3) for i, v in enumerate(val.box.ap50)},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    onnx = Path(trained.export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False))
    dest = ROOT / "web/public/models/parking-yolov8n.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, dest)
    print("exported", dest)


if __name__ == "__main__":
    main()
