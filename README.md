# Parking Space Detector

Counts free and occupied bays in an aerial photo of a parking lot, for lot operators who want occupancy without installing sensors. A YOLOv8 model runs in the browser, so photos never leave the device; it scores mAP50 0.963 on six held out photos, and between 0.76 and 0.94 in cross validation, so it misses some bays on lots unlike the training photos.

## Live Demo

https://mq-parking-space-detector.netlify.app/

## Tech Stack

TypeScript, React, Vite, Node.js, ONNX Runtime Web, Vitest, Python, Ultralytics YOLOv8, ONNX, Netlify

## Getting Started

Web app (Node.js 20 or newer):

```bash
git clone https://github.com/Qasim00760/parking-space-detector.git
cd parking-space-detector/web
npm install
npm run dev
```

Open http://localhost:5173. `npm test` runs the unit tests and a parity test that checks the browser model gives the same counts as Ultralytics. `npm run build` writes the production site to `web/dist`.

Retrain the model (Python 3.10 or newer):

```bash
pip install -r training/requirements.txt
python training/train.py --epochs 100
```

The model was trained on 24 labelled photos and tested on 6. The few "partially occupied" boxes were merged into occupied.

## Environment Variables

None. The app has no backend and uses no API keys. `.env.example` is included and explains this.

## Screenshots

![Web app counting free and occupied bays](docs/screenshots/app.jpg)

## Project Structure

```
web/          React app: detector worker, letterbox, decoding, NMS, UI and tests
training/     training, cross validation and test fixture scripts
data/         labelled photos in YOLO format
models/       trained weights
reports/      validation metrics
docs/         screenshots and figures
netlify.toml  Netlify build settings
```
