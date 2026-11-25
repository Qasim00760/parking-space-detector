import metrics from "../../reports/metrics.json";

const pct = (v: number) => `${Math.round(v * 100)}%`;

export const MODEL_CARD = {
  summary:
    "YOLOv8 nano, fine-tuned on 24 labelled aerial photos of parking lots with 705 marked bays, and tested on 6 photos it never saw during training. Each bay is labelled free or occupied.",
  limits:
    "It works best on top-down or steep drone views where the bay lines are visible. Street-level photos, night shots and lots without painted lines are outside what it was trained on, so expect missed or wrong bays there.",
  caption: `Results on the held-out validation photos (${metrics.instances} bays)`,
  rows: [
    ["mAP at IoU 0.5", metrics.mAP50.toFixed(3)],
    ["mAP at IoU 0.5 to 0.95", metrics.mAP50_95.toFixed(3)],
    ["Precision", pct(metrics.precision)],
    ["Recall", pct(metrics.recall)],
    ["mAP 0.5, free bays", metrics.per_class_mAP50.free.toFixed(3)],
    ["mAP 0.5, occupied bays", metrics.per_class_mAP50.occupied.toFixed(3)],
    ["Model size", "3.0M parameters, 12 MB ONNX"],
  ] as [string, string][],
};
