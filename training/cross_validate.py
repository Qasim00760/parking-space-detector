"""5-fold cross-validation over all 30 labelled images.

The fixed validation split has only 6 images, so this gives a steadier
estimate of how the model does on parking lots it has not seen.

    python training/cross_validate.py --epochs 40
"""

import argparse
import json
import shutil
import statistics
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from train import ROOT, TRAIN_ARGS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()

    images = sorted((ROOT / "data").glob("*/images/*"))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(images))
    folds = np.array_split(order, args.folds)
    work = ROOT / "runs/cv"
    results = []
    for k, test_idx in enumerate(folds):
        done = work / f"fold{k}.json"
        if done.exists():  # resume: keep folds that already finished
            results.append(json.loads(done.read_text()))
            print("skip", results[-1], flush=True)
            continue
        fold_dir = work / f"fold{k}"
        shutil.rmtree(fold_dir, ignore_errors=True)
        for split, idx in (("train", [i for i in order if i not in set(test_idx)]), ("val", test_idx)):
            (fold_dir / split / "images").mkdir(parents=True)
            (fold_dir / split / "labels").mkdir(parents=True)
            for i in idx:
                img = images[i]
                shutil.copy(img, fold_dir / split / "images" / img.name)
                shutil.copy(img.parent.parent / "labels" / (img.stem + ".txt"), fold_dir / split / "labels")
        cfg = fold_dir / "data.yaml"
        cfg.write_text(f"path: {fold_dir}\ntrain: train/images\nval: val/images\nnames:\n  0: free\n  1: occupied\n")
        model = YOLO("yolov8n.pt")
        model.train(data=str(cfg), epochs=args.epochs, project=str(work), name=f"run{k}", exist_ok=True, **TRAIN_ARGS)
        val = YOLO(str(work / f"run{k}/weights/best.pt")).val(data=str(cfg), split="val", plots=False, verbose=False)
        results.append({"fold": k, "test_images": len(test_idx), "mAP50": float(val.box.map50),
                        "mAP50_95": float(val.box.map), "precision": float(val.box.mp), "recall": float(val.box.mr)})
        done.write_text(json.dumps(results[-1]))
        print(results[-1], flush=True)

    summary = {m: {"mean": round(statistics.mean(r[m] for r in results), 3),
                   "std": round(statistics.stdev(r[m] for r in results), 3)}
               for m in ("mAP50", "mAP50_95", "precision", "recall")}
    out = {"folds": args.folds, "epochs": args.epochs, "summary": summary,
           "per_fold": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in results]}
    (ROOT / "reports/cross_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
