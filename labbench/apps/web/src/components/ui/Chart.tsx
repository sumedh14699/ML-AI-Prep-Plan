import { fmt } from "../../lib/rng";

export const PALETTE = ["var(--c-model)", "var(--c-data)", "var(--c-loss)", "var(--accent)", "#c9a227", "#d1453b"];

export interface Series {
  name: string;
  pts: [number, number][];
  color?: string;
  dashed?: boolean;
  dots?: boolean;
  width?: number;
}

/** Lightweight SVG line chart used across labs. */
export function LineChart({
  series,
  xLabel,
  yLabel,
  height = 200,
  xDomain,
  yDomain,
  vLines = [],
  hLines = [],
  logY = false,
}: {
  series: Series[];
  xLabel?: string;
  yLabel?: string;
  height?: number;
  xDomain?: [number, number];
  yDomain?: [number, number];
  vLines?: { x: number; label?: string; color?: string }[];
  hLines?: { y: number; label?: string; color?: string }[];
  logY?: boolean;
}) {
  const W = 520,
    H = height,
    pl = 46,
    pr = 10,
    pt = 10,
    pb = 34;
  const tY = (v: number) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);
  const all = series.flatMap((s) => s.pts).filter((p) => isFinite(p[0]) && isFinite(p[1]));
  let [x0, x1] = xDomain ?? [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0]))];
  let [y0, y1] = yDomain ?? [Math.min(...all.map((p) => tY(p[1]))), Math.max(...all.map((p) => tY(p[1])))];
  if (yDomain && logY) [y0, y1] = [tY(yDomain[0]), tY(yDomain[1])];
  if (!all.length || !isFinite(x0)) [x0, x1, y0, y1] = [0, 1, 0, 1];
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) {
    y1 = y0 + 1;
    y0 = y0 - 1;
  }
  const pad = yDomain ? 0 : (y1 - y0) * 0.06;
  y0 -= pad;
  y1 += pad;
  const sx = (x: number) => pl + ((x - x0) / (x1 - x0)) * (W - pl - pr);
  const sy = (y: number) => pt + (1 - (tY(y) - y0) / (y1 - y0)) * (H - pt - pb);
  const syRaw = (y: number) => pt + (1 - (y - y0) / (y1 - y0)) * (H - pt - pb);
  const ticks = (a: number, b: number) => [0, 1, 2, 3, 4].map((i) => a + ((b - a) * i) / 4);
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel ?? "y"} versus ${xLabel ?? "x"}`}>
        {ticks(y0, y1).map((t, i) => (
          <g key={"y" + i}>
            <line x1={pl} x2={W - pr} y1={syRaw(t)} y2={syRaw(t)} className="grid" />
            <text x={pl - 6} y={syRaw(t) + 4} textAnchor="end" className="tick">
              {logY ? "1e" + t.toFixed(1) : fmt(t, Math.abs(y1 - y0) < 5 ? 2 : 0)}
            </text>
          </g>
        ))}
        {ticks(x0, x1).map((t, i) => (
          <text key={"x" + i} x={sx(t)} y={H - pb + 16} textAnchor="middle" className="tick">
            {fmt(t, Math.abs(x1 - x0) < 5 ? 2 : 0)}
          </text>
        ))}
        {vLines.map((v, i) => (
          <g key={"v" + i}>
            <line x1={sx(v.x)} x2={sx(v.x)} y1={pt} y2={H - pb} stroke={v.color ?? "var(--muted)"} strokeDasharray="4 3" />
            {v.label && (
              <text x={sx(v.x) + 4} y={pt + 12} className="tick">
                {v.label}
              </text>
            )}
          </g>
        ))}
        {hLines.map((h, i) => (
          <g key={"h" + i}>
            <line x1={pl} x2={W - pr} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color ?? "var(--muted)"} strokeDasharray="4 3" />
            {h.label && (
              <text x={W - pr - 4} y={sy(h.y) - 4} textAnchor="end" className="tick">
                {h.label}
              </text>
            )}
          </g>
        ))}
        {series.map((s, si) => {
          const col = s.color ?? PALETTE[si % PALETTE.length];
          const pts = s.pts.filter((p) => isFinite(p[0]) && isFinite(p[1]));
          return (
            <g key={s.name}>
              {!s.dots && (
                <polyline
                  fill="none"
                  stroke={col}
                  strokeWidth={s.width ?? 2.2}
                  strokeDasharray={s.dashed ? "6 4" : undefined}
                  points={pts.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" ")}
                />
              )}
              {s.dots && pts.map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={3} fill={col} />)}
            </g>
          );
        })}
        <line x1={pl} x2={pl} y1={pt} y2={H - pb} className="axis" />
        <line x1={pl} x2={W - pr} y1={H - pb} y2={H - pb} className="axis" />
        {xLabel && (
          <text x={(W + pl) / 2} y={H - 4} textAnchor="middle" className="axlabel">
            {xLabel}
          </text>
        )}
        {yLabel && (
          <text x={12} y={H / 2} textAnchor="middle" className="axlabel" transform={`rotate(-90 12 ${H / 2})`}>
            {yLabel}
          </text>
        )}
      </svg>
      {series.length > 1 && (
        <div className="legend">
          {series.map((s, i) => (
            <span key={s.name}>
              <i style={{ background: s.color ?? PALETTE[i % PALETTE.length] }} />
              {s.name}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function Bars({
  items,
  max,
  digits = 2,
  unit = "",
  highlight,
}: {
  items: { label: string; value: number; color?: string }[];
  max?: number;
  digits?: number;
  unit?: string;
  highlight?: number;
}) {
  const m = max ?? Math.max(1e-9, ...items.map((i) => Math.abs(i.value)));
  return (
    <div className="bars">
      {items.map((it, i) => (
        <div key={it.label + i} className={"bar " + (highlight === i ? "hl" : "")}>
          <span className="bl">{it.label}</span>
          <span className="bt">
            <span style={{ width: `${Math.min(100, (Math.abs(it.value) / m) * 100)}%`, background: it.color ?? "var(--accent)" }} />
          </span>
          <span className="bv">
            {fmt(it.value, digits)}
            {unit}
          </span>
        </div>
      ))}
    </div>
  );
}

/** Colour scale for heatmaps: -1..1 → blue..white..orange */
export function divColor(v: number) {
  const t = Math.max(-1, Math.min(1, v));
  const a = Math.abs(t);
  return t >= 0 ? `rgba(231,111,81,${0.08 + a * 0.85})` : `rgba(47,111,237,${0.08 + a * 0.85})`;
}
export function seqColor(v: number) {
  const t = Math.max(0, Math.min(1, v));
  return `rgba(47,111,237,${0.05 + t * 0.9})`;
}

export function Heatmap({
  data,
  rowLabels,
  colLabels,
  diverging = false,
  digits = 2,
  onCell,
  showValues = true,
}: {
  data: number[][];
  rowLabels?: string[];
  colLabels?: string[];
  diverging?: boolean;
  digits?: number;
  onCell?: (r: number, c: number) => void;
  showValues?: boolean;
}) {
  const m = Math.max(1e-9, ...data.flat().map(Math.abs));
  return (
    <div className="heat" style={{ gridTemplateColumns: `${rowLabels ? "auto " : ""}repeat(${data[0]?.length ?? 0}, minmax(28px, 1fr))` }}>
      {colLabels && (
        <>
          {rowLabels && <span />}
          {colLabels.map((c, i) => (
            <span key={"c" + i} className="hl-col">
              {c}
            </span>
          ))}
        </>
      )}
      {data.map((row, r) => (
        <div key={r} style={{ display: "contents" }}>
          {rowLabels && <span className="hl-row">{rowLabels[r]}</span>}
          {row.map((v, c) => (
            <span
              key={c}
              className="hcell"
              onClick={onCell ? () => onCell(r, c) : undefined}
              style={{ background: diverging ? divColor(v / m) : seqColor(v / m), cursor: onCell ? "pointer" : undefined }}
              title={fmt(v, digits)}
            >
              {showValues ? fmt(v, digits) : ""}
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}
