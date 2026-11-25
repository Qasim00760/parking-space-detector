import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { Detection } from "../detector/types";

export const COLORS = { free: "#2e9d63", occupied: "#d4493c" } as const;

interface Props {
  image: HTMLImageElement | null;
  detections: Detection[];
  show: { free: boolean; occupied: boolean };
  busy: boolean;
}

export interface StageHandle { exportPng(): Promise<Blob | null> }

function draw(ctx: CanvasRenderingContext2D, img: HTMLImageElement, dets: Detection[], show: Props["show"]) {
  const { naturalWidth: w, naturalHeight: h } = img;
  ctx.canvas.width = w;
  ctx.canvas.height = h;
  ctx.drawImage(img, 0, 0);
  const line = Math.max(2, Math.round(Math.max(w, h) / 400));
  for (const d of dets) {
    if (!show[d.cls]) continue;
    ctx.fillStyle = d.cls === "free" ? "rgba(46,157,99,0.28)" : "rgba(212,73,60,0.22)";
    ctx.fillRect(d.x, d.y, d.w, d.h);
    ctx.strokeStyle = COLORS[d.cls];
    ctx.lineWidth = line;
    ctx.strokeRect(d.x, d.y, d.w, d.h);
  }
}

export const Stage = forwardRef<StageHandle, Props>(function Stage({ image, detections, show, busy }, ref) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (ctx && image) draw(ctx, image, detections, show);
  }, [image, detections, show]);

  useImperativeHandle(ref, () => ({
    exportPng: () => new Promise((resolve) => (canvas.current ? canvas.current.toBlob(resolve, "image/png") : resolve(null))),
  }));

  return (
    <div className="stage" aria-busy={busy}>
      <canvas ref={canvas} className="stage-canvas" role="img" aria-label="Parking lot with detected spaces outlined" />
      {busy && <div className="stage-scan" aria-hidden="true" />}
    </div>
  );
});
