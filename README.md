# Parking Space Detector

Upload an aerial photo of a parking lot and see how many bays are free. A
YOLOv8 model finds every marked bay and classifies it as free or occupied. The
model runs in the browser with ONNX Runtime Web, so photos are never uploaded
anywhere.

**Live demo:** https://mq-parking-space-detector.netlify.app/

![The web app counting free and occupied bays](docs/images/app.jpg)

## What it does

- Detects parking bays in a top-down or drone photo and labels each one free or occupied
- Shows the count of free bays, occupied bays and the occupancy rate on an availability board
- Confidence slider and free/occupied toggles that update instantly, without running the model again
- Upload, drag and drop, or paste a photo, or try one of six lots the model never saw in training
- Download the annotated image as a PNG

## Results

Trained on 24 labelled photos (705 bays) and tested on 6 held-out photos (198 bays):

| Metric | Value |
|---|---|
| mAP at IoU 0.5 | 0.963 |
| mAP at IoU 0.5 to 0.95 | 0.793 |
| Precision | 0.916 |
| Recall | 0.883 |
| mAP 0.5, free bays | 0.947 |
| mAP 0.5, occupied bays | 0.979 |

Six test photos is a small sample, and the score depends on which lots end up
in the test set. In two folds of a 5-fold cross-validation over all 30 photos
(40 epochs each) the model scored mAP50 0.76 and 0.94, with recall 0.56 and
0.88. So expect it to miss some bays on lots that look unlike the training
photos. `training/cross_validate.py` runs the full check.

![Detections on three test photos: green is free, red is occupied](docs/images/detections.jpg)

## How it works

1. The photo is letterboxed to 640 x 640 (scaled on its long side, padded with gray), the same way Ultralytics does it.
2. A YOLOv8n model exported to ONNX runs in a Web Worker with ONNX Runtime Web (WebAssembly), so the page stays responsive.
3. The raw output (8,400 candidate boxes) is decoded, mapped back to the original image, and passed through class-agnostic non-maximum suppression so one bay is never counted as both free and occupied.
4. The model runs once at a low threshold; the confidence slider then filters the kept boxes, which gives the same result as running again at the higher threshold.

A parity test runs the ONNX file in Node with the same decoding code and checks
that the counts match what Ultralytics reports on the same image.

## Data and training

- 30 aerial photos of parking lots in YOLO format: 24 for training, 6 for validation.
- The original labels had a third class, `partially_occupied`, with only 6 boxes in the whole set. That is too few to learn from, so those boxes were merged into `occupied`.
- YOLOv8n fine-tuned for 100 epochs at 640 px with vertical and horizontal flips, small rotations and mosaic augmentation, fixed seed.
- The previous model in this project was retrained from scratch here so that the metrics above can be reproduced from the files in this repo.

## Project structure

```
parking-space-detector/
├── data/                      # images and YOLO labels (train/val) and data.yaml
├── training/
│   ├── train.py               # fine-tune, evaluate, export to ONNX
│   ├── cross_validate.py      # 5-fold cross-validation over all 30 photos
│   ├── make_fixture.py        # builds the ONNX parity test fixture
│   └── requirements.txt
├── models/parking-yolov8n.pt  # trained PyTorch weights
├── reports/                   # metrics.json, cross_validation.json
├── web/                       # Vite + React + TypeScript app
│   ├── src/detector/          # worker, letterbox, decoding, NMS
│   ├── src/components/        # image stage and availability board
│   ├── public/models/         # parking-yolov8n.onnx
│   ├── public/samples/        # the six validation photos
│   └── tests/                 # unit tests and the ONNX parity test (Vitest)
├── docs/images/               # README figures
└── netlify.toml               # builds web/ on Netlify
```

## Run it

Web app (Node.js 20 or newer):

```bash
cd web
npm install
npm run dev      # local server
npm test         # unit tests and ONNX parity test
npm run build    # production build in web/dist
```

Training (Python 3.10 or newer):

```bash
pip install -r training/requirements.txt
python training/train.py --epochs 100
python training/cross_validate.py --epochs 40
```

`train.py` writes the weights to `models/`, the metrics to `reports/metrics.json`
and the ONNX model to `web/public/models/`.

## Limitations

- The data set is small (30 photos). The model does well on top-down and steep drone views with painted bay lines, and less well on street-level photos, night shots, snow, or lots without lines.
- A bay is detected only if its outline is visible, so a long row of cars hiding all the lines can be under-counted.
- Bays that are partly blocked are counted as occupied.

## Tech stack

Python, Ultralytics YOLOv8, PyTorch, ONNX, ONNX Runtime Web, TypeScript, React, Vite, Vitest, Node.js, Netlify
