import { useEffect, useRef } from "react";
import type { P } from "../../lib/datasets";

export const DOM = 1.25; // plotted domain is [-DOM, DOM]²
export const C0 = [42, 157, 143];
export const C1 = [231, 111, 81];

/**
 * Canvas showing 2D points over an optional probability field.
 * predict(x, y) returns P(class 1). onClick returns data coordinates.
 */
export function PlotCanvas({
  points,
  predict,
  size = 320,
  onClick,
  highlight = [],
  extra,
  res = 50,
  testPoints = [],
}: {
  points: P[];
  predict?: (x: number, y: number) => number;
  size?: number;
  onClick?: (x: number, y: number, e: React.MouseEvent) => void;
  highlight?: number[];
  extra?: (ctx: CanvasRenderingContext2D, toPx: (x: number, y: number) => [number, number]) => void;
  res?: number;
  testPoints?: P[];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d")!;
    const S = size;
    const toPx = (x: number, y: number): [number, number] => [((x + DOM) / (2 * DOM)) * S, (1 - (y + DOM) / (2 * DOM)) * S];
    ctx.clearRect(0, 0, S, S);
    if (predict) {
      const cell = S / res;
      for (let i = 0; i < res; i++)
        for (let j = 0; j < res; j++) {
          const x = -DOM + ((i + 0.5) / res) * 2 * DOM;
          const y = DOM - ((j + 0.5) / res) * 2 * DOM;
          const p = Math.max(0, Math.min(1, predict(x, y)));
          const col = C0.map((c0, k) => Math.round(c0 + (C1[k] - c0) * p));
          const a = 0.12 + Math.abs(p - 0.5) * 0.6;
          ctx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${a})`;
          ctx.fillRect(i * cell, j * cell, cell + 1, cell + 1);
        }
    } else {
      ctx.fillStyle = "rgba(128,128,128,0.06)";
      ctx.fillRect(0, 0, S, S);
    }
    ctx.strokeStyle = "rgba(128,128,128,0.35)";
    ctx.beginPath();
    ctx.moveTo(S / 2, 0);
    ctx.lineTo(S / 2, S);
    ctx.moveTo(0, S / 2);
    ctx.lineTo(S, S / 2);
    ctx.stroke();
    const hl = new Set(highlight);
    const draw = (p: P, i: number, test: boolean) => {
      const [px, py] = toPx(p.x, p.y);
      const col = p.c ? C1 : C0;
      ctx.beginPath();
      ctx.arc(px, py, hl.has(i) && !test ? 6 : 4, 0, Math.PI * 2);
      ctx.fillStyle = test ? "white" : `rgb(${col[0]},${col[1]},${col[2]})`;
      ctx.fill();
      ctx.lineWidth = test ? 2.5 : hl.has(i) ? 2.5 : 1;
      ctx.strokeStyle = test ? `rgb(${col[0]},${col[1]},${col[2]})` : hl.has(i) ? "#000" : "white";
      ctx.stroke();
    };
    points.forEach((p, i) => draw(p, i, false));
    testPoints.forEach((p, i) => draw(p, i, true));
    extra?.(ctx, toPx);
  }, [points, predict, size, highlight, extra, res, testPoints]);
  return (
    <canvas
      ref={ref}
      width={size}
      height={size}
      className="plotcanvas"
      style={{ cursor: onClick ? "crosshair" : undefined }}
      onClick={(e) => {
        if (!onClick) return;
        const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
        const x = ((e.clientX - r.left) / r.width) * 2 * DOM - DOM;
        const y = DOM - ((e.clientY - r.top) / r.height) * 2 * DOM;
        onClick(x, y, e);
      }}
    />
  );
}
