import type { Detection } from "../detector/types";
import { summarize } from "../detector/geometry";

interface Props { detections: Detection[] | null; ms: number | null; modelReady: boolean }

export function Board({ detections, ms, modelReady }: Props) {
  const s = detections ? summarize(detections) : null;
  const pct = s ? Math.round(s.occupancy * 100) : 0;
  return (
    <aside className="board" aria-live="polite">
      <div className="board-sign">
        <span className="board-p" aria-hidden="true">P</span>
        <span className="board-sign-text">Spaces available</span>
      </div>
      <div className="board-free">
        <span className="board-free-num">{s ? s.free : "--"}</span>
        <span className="board-free-label">free</span>
      </div>
      <dl className="board-stats">
        <div><dt>Occupied</dt><dd className="occ">{s ? s.occupied : "--"}</dd></div>
        <div><dt>Spaces found</dt><dd>{s ? s.total : "--"}</dd></div>
        <div><dt>Occupancy</dt><dd>{s ? `${pct}%` : "--"}</dd></div>
      </dl>
      <div className="meter" role="img" aria-label={s ? `${pct}% occupied` : "No result yet"}>
        <span className="meter-occ" style={{ width: `${pct}%` }} />
      </div>
      <p className="board-foot">
        {!modelReady ? "Loading the model in your browser" : ms !== null ? `Detected in ${Math.round(ms)} ms on this device` : "Pick a sample or upload a photo"}
      </p>
    </aside>
  );
}
