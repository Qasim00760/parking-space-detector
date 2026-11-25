import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web/wasm";
import { decode, summarize } from "../src/detector/geometry";

const here = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const modelPath = here("../public/models/parking-yolov8n.onnx");
const fixture = here("./fixtures/lot-e.json");

// Runs the exported ONNX model the way the browser does and checks it agrees
// with Ultralytics on the same image (fixture made by training/make_fixture.py).
describe.skipIf(!existsSync(modelPath) || !existsSync(fixture))("ONNX model parity", () => {
  it("matches the Ultralytics counts on a validation image", async () => {
    const meta = JSON.parse(readFileSync(fixture, "utf8"));
    const rgb = readFileSync(here("./fixtures/lot-e.rgb"));
    const size = 640;
    const area = size * size;
    const input = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      input[i] = rgb[i * 3] / 255;
      input[area + i] = rgb[i * 3 + 1] / 255;
      input[2 * area + i] = rgb[i * 3 + 2] / 255;
    }
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(readFileSync(modelPath));
    const out = (await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, size, size]) }))[session.outputNames[0]];
    const lb = { size, scale: meta.scale, padX: meta.padX, padY: meta.padY };
    const s = summarize(decode(out.data as Float32Array, out.dims[2], lb, meta.width, meta.height, 0.35, 0.6));
    expect(Math.abs(s.free - meta.expected.free)).toBeLessThanOrEqual(1);
    expect(Math.abs(s.occupied - meta.expected.occupied)).toBeLessThanOrEqual(1);
  });
});
