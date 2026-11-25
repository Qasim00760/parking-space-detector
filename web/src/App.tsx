import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useDetector } from "./detector/useDetector";
import type { Detection } from "./detector/types";
import { Stage, type StageHandle } from "./components/Stage";
import { Board } from "./components/Board";
import { SAMPLES } from "./samples";
import { MODEL_CARD } from "./modelCard";

const REPO = "https://github.com/Qasim00760/parking-space-detector";

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("This file could not be opened as an image. Try a JPG, PNG or WebP."));
    img.src = src;
  });
}

export default function App() {
  const { status, detect } = useDetector();
  const stage = useRef<StageHandle>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [name, setName] = useState("");
  const [all, setAll] = useState<Detection[] | null>(null);
  const [ms, setMs] = useState<number | null>(null);
  const [conf, setConf] = useState(0.35);
  const [show, setShow] = useState({ free: true, occupied: true });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  const detections = useMemo(() => all?.filter((d) => d.score >= conf) ?? null, [all, conf]);

  const run = useCallback(async (blob: Blob, label: string) => {
    setError("");
    setBusy(true);
    setAll(null);
    setMs(null);
    setName(label);
    try {
      const url = URL.createObjectURL(blob);
      setImage(await loadImage(url));
      // detect once at a low threshold; the slider then filters instantly
      const r = await detect(blob, 0.1);
      setAll(r.detections);
      setMs(r.ms);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, [detect]);

  const runSample = useCallback(async (file: string, label: string) => {
    const res = await fetch(`/samples/${file}`);
    run(await res.blob(), label);
  }, [run]);

  const onFiles = (files: FileList | null) => {
    const f = files?.[0];
    if (!f) return;
    if (!f.type.startsWith("image/")) { setError(`${f.name} is not an image. Upload a JPG, PNG or WebP photo.`); return; }
    run(f, f.name);
  };

  useEffect(() => {
    if (status.state === "ready" && !image && !busy) runSample(SAMPLES[0].file, SAMPLES[0].label);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status.state]);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => onFiles(e.clipboardData?.files ?? null);
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

  const download = async () => {
    const blob = await stage.current?.exportPng();
    if (!blob) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${name.replace(/\.[^.]+$/, "") || "parking"}-detected.png`;
    a.click();
  };

  const ready = status.state === "ready";

  return (
    <>
      <header className="top">
        <a className="brand" href="/">
          <span className="brand-p" aria-hidden="true">P</span>
          <span>Parking Space Detector</span>
        </a>
        <nav className="top-nav">
          <a href="#how">How it works</a>
          <a href="#model">Model</a>
          <a href={REPO}>Source code</a>
        </nav>
      </header>

      <main>
        <section className="intro">
          <h1>Count free parking spaces from one aerial photo.</h1>
          <p>
            A YOLOv8 model finds every marked bay and says whether a car is in it. It runs in your browser,
            so the photo never leaves your device.
          </p>
        </section>

        <section className="workspace" aria-label="Detector">
          <div
            className={`drop${dragging ? " is-dragging" : ""}${image ? "" : " is-empty"}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); onFiles(e.dataTransfer.files); }}
          >
            {image ? (
              <Stage ref={stage} image={image} detections={detections ?? []} show={show} busy={busy} />
            ) : (
              <div className="drop-empty">
                {status.state === "loading" && (
                  <>
                    <p>Loading the model, {Math.round(status.progress * 100)}%</p>
                    <div className="load-bar"><span style={{ width: `${status.progress * 100}%` }} /></div>
                  </>
                )}
                {status.state === "error" && <p>The model could not load: {status.message}. Refresh the page to try again.</p>}
              </div>
            )}
            {dragging && <div className="drop-hint">Drop the photo to scan it</div>}
          </div>

          <Board detections={detections} ms={ms} modelReady={ready} />

          <div className="controls">
            <div className="controls-row">
              <button className="btn primary" onClick={() => fileInput.current?.click()} disabled={!ready || busy}>
                Upload a photo
              </button>
              <input ref={fileInput} type="file" accept="image/*" hidden onChange={(e) => { onFiles(e.target.files); e.target.value = ""; }} />
              <button className="btn" onClick={download} disabled={!detections || busy}>Download result</button>
              <span className="file-name" title={name}>{busy ? "Scanning…" : name}</span>
            </div>
            <div className="controls-row">
              <label className="check free">
                <input type="checkbox" checked={show.free} onChange={(e) => setShow({ ...show, free: e.target.checked })} />
                Show free
              </label>
              <label className="check occupied">
                <input type="checkbox" checked={show.occupied} onChange={(e) => setShow({ ...show, occupied: e.target.checked })} />
                Show occupied
              </label>
              <label className="slider">
                <span>Minimum confidence <output>{Math.round(conf * 100)}%</output></span>
                <input type="range" min={0.1} max={0.9} step={0.05} value={conf} onChange={(e) => setConf(Number(e.target.value))} />
              </label>
            </div>
            {error && <p className="error" role="alert">{error}</p>}
            <p className="hint">You can also drag a photo onto the image or paste one with Ctrl+V.</p>
          </div>
        </section>

        <section className="samples" aria-labelledby="samples-title">
          <h2 id="samples-title">Try a parking lot the model has not seen</h2>
          <ul>
            {SAMPLES.map((s) => (
              <li key={s.file}>
                <button className={name === s.label ? "is-active" : ""} onClick={() => runSample(s.file, s.label)} disabled={!ready || busy}>
                  <img src={`/samples/${s.file}`} alt="" loading="lazy" />
                  <span>{s.label}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>

        <section id="how" className="how">
          <h2>How it works</h2>
          <ol>
            <li>
              <h3>Resize</h3>
              <p>The photo is scaled to 640 pixels on its long side and padded to a square, keeping its proportions.</p>
            </li>
            <li>
              <h3>Detect</h3>
              <p>A YOLOv8 nano model, exported to ONNX and run with ONNX Runtime Web in a background worker, predicts a box and a class for each bay.</p>
            </li>
            <li>
              <h3>Count</h3>
              <p>Overlapping boxes are merged so no bay is counted twice, then free and occupied bays are totalled.</p>
            </li>
          </ol>
        </section>

        <section id="model" className="model">
          <h2>About the model</h2>
          <div className="model-grid">
            <div>
              <p>{MODEL_CARD.summary}</p>
              <p className="muted">{MODEL_CARD.limits}</p>
            </div>
            <table>
              <caption>{MODEL_CARD.caption}</caption>
              <tbody>
                {MODEL_CARD.rows.map(([k, v]) => (
                  <tr key={k}><th scope="row">{k}</th><td>{v}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>

      <footer className="foot">
        <span>Built by Muhammad Qasim</span>
        <a href={REPO}>GitHub</a>
        <a href="https://qasim.devsil.com">Portfolio</a>
      </footer>
    </>
  );
}
