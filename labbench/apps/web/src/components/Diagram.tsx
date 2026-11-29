import { memo, useMemo, useState } from "react";
import { ReactFlow, Background, Handle, MarkerType, Position, type Node, type Edge, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Stepper } from "./ui/Controls";

export interface DNode {
  id: string;
  label: string;
  x: number;
  y: number;
  detail: string;
  kind?: "data" | "model" | "loss" | "hw" | "net" | "app" | "other";
}
export interface DStep {
  text: string;
  active: string[];
}

const KIND_LABEL: Record<string, string> = {
  data: "data / input",
  model: "model / computation",
  loss: "loss / objective",
  hw: "hardware",
  net: "network / link",
  app: "application / output",
  other: "other",
};

/** A node with an invisible connection point on every side, so arrows can attach to whichever side faces the target. */
const DiagramNode = memo(function DiagramNode({ data }: NodeProps) {
  const d = data as { label: string; order?: number };
  const sides: [Position, string][] = [[Position.Top, "t"], [Position.Right, "r"], [Position.Bottom, "b"], [Position.Left, "l"]];
  return (
    <>
      {sides.map(([pos, k]) => (
        <span key={k}>
          <Handle type="target" id={"t-" + k} position={pos} className="dhandle" isConnectable={false} />
          <Handle type="source" id={"s-" + k} position={pos} className="dhandle" isConnectable={false} />
        </span>
      ))}
      {d.order ? <span className="dorder">{d.order}</span> : null}
      <span className="dlabel">{d.label}</span>
    </>
  );
});
const nodeTypes = { dn: DiagramNode };

/** Rough box size from the label, so wide labels get wider boxes (and long ones wrap). */
function sizeOf(label: string) {
  const w = Math.min(210, Math.max(112, Math.round(label.length * 7.6 + 34)));
  const lines = Math.max(1, Math.ceil((label.length * 7.6) / (w - 30)));
  return { w, h: 16 * lines + 24 };
}

type Box = DNode & { w: number; h: number };
type Side = "t" | "r" | "b" | "l";
const OUT: Record<Side, [number, number]> = { t: [0, -1], r: [1, 0], b: [0, 1], l: [-1, 0] };
const anchor = (n: Box, k: Side): [number, number] => (k === "t" ? [n.x + n.w / 2, n.y] : k === "b" ? [n.x + n.w / 2, n.y + n.h] : k === "l" ? [n.x, n.y + n.h / 2] : [n.x + n.w, n.y + n.h / 2]);

/** Approximate the polyline an arrow will take between two sides, so we can test it against the other boxes. */
function poly(a: Box, sa: Side, b: Box, sb: Side): [number, number][] {
  const A = anchor(a, sa),
    B = anchor(b, sb);
  const a1: [number, number] = [A[0] + OUT[sa][0] * 18, A[1] + OUT[sa][1] * 18];
  const b1: [number, number] = [B[0] + OUT[sb][0] * 18, B[1] + OUT[sb][1] * 18];
  const aH = sa === "l" || sa === "r",
    bH = sb === "l" || sb === "r";
  let mid: [number, number][];
  if (aH && bH) {
    const mx = (a1[0] + b1[0]) / 2;
    mid = [[mx, a1[1]], [mx, b1[1]]];
  } else if (!aH && !bH) {
    const my = (a1[1] + b1[1]) / 2;
    mid = [[a1[0], my], [b1[0], my]];
  } else if (aH) mid = [[b1[0], a1[1]]];
  else mid = [[a1[0], b1[1]]];
  return [A, a1, ...mid, b1, B];
}

/** How many other boxes would this arrow cross? */
function crossings(p: [number, number][], others: Box[]) {
  let hits = 0;
  for (const o of others) {
    let hit = false;
    for (let i = 0; i < p.length - 1 && !hit; i++) {
      const [x1, y1] = p[i],
        [x2, y2] = p[i + 1];
      const l = Math.min(x1, x2),
        r = Math.max(x1, x2),
        t = Math.min(y1, y2),
        bt = Math.max(y1, y2);
      if (r > o.x - 4 && l < o.x + o.w + 4 && bt > o.y - 4 && t < o.y + o.h + 4) hit = true;
    }
    if (hit) hits++;
  }
  return hits;
}

/** Choose which side of each box the arrow leaves and enters: facing sides by default, but a detour if the direct route would cut through another box. */
function sides(a: Box, b: Box, all: Box[]) {
  const dx = b.x - a.x,
    dy = b.y - a.y;
  const facing: [Side, Side] = Math.abs(dx) >= 60 ? (dx >= 0 ? ["r", "l"] : ["l", "r"]) : dy >= 0 ? ["b", "t"] : ["t", "b"];
  const cands: [Side, Side][] = [facing];
  const SIDES: Side[] = ["t", "r", "b", "l"];
  for (const sa of SIDES) for (const sb of SIDES) if (!(sa === facing[0] && sb === facing[1])) cands.push([sa, sb]);
  const others = all.filter((n) => n.id !== a.id && n.id !== b.id);
  let best = facing,
    bestScore = Infinity;
  cands.forEach(([sa, sb], i) => {
    const p = poly(a, sa, b, sb);
    let len = 0;
    for (let k = 0; k < p.length - 1; k++) len += Math.abs(p[k + 1][0] - p[k][0]) + Math.abs(p[k + 1][1] - p[k][1]);
    const score = crossings(p, others) * 10000 + len + (i === 0 ? 0 : 60);
    if (score < bestScore) {
      bestScore = score;
      best = [sa, sb];
    }
  });
  return { s: "s-" + best[0], t: "t-" + best[1] };
}

/**
 * Clickable flow/architecture diagram. Arrows show the direction things flow.
 * With `steps`, it becomes a step-through animation that highlights the active boxes and explains each stage.
 */
export function Diagram({
  title,
  nodes,
  edges,
  height = 240,
  steps,
}: {
  title: string;
  nodes: DNode[];
  edges: ([string, string] | [string, string, string])[];
  height?: number;
  steps?: DStep[];
}) {
  const [sel, setSel] = useState<DNode | null>(null);
  const [step, setStep] = useState(0);
  const active = steps ? new Set(steps[step]?.active ?? []) : null;
  // Spread the author's coordinates just enough that no two boxes overlap, keeping the arrangement.
  const laid = useMemo(() => {
    const raw = nodes.map((n) => sizeOf(n.label));
    const W = Math.max(...raw.map((r) => r.w)),
      H = Math.max(...raw.map((r) => r.h));
    // one common box size keeps columns aligned, so arrows run down the gaps between boxes instead of through them
    const sz = new Map(nodes.map((n) => [n.id, { w: W, h: H }]));
    let sx = 1,
      sy = 1;
    for (let i = 0; i < nodes.length; i++)
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i],
          b = nodes[j];
        const A = sz.get(a.id)!,
          B = sz.get(b.id)!;
        const dx = Math.abs(a.x - b.x),
          dy = Math.abs(a.y - b.y);
        const needX = (A.w + B.w) / 2 + 40,
          needY = (A.h + B.h) / 2 + 36;
        if (dx < needX && dy < needY) {
          const fx = dx > 0 ? needX / dx : Infinity,
            fy = dy > 0 ? needY / dy : Infinity;
          if (fx <= fy) sx = Math.max(sx, fx);
          else sy = Math.max(sy, fy);
        }
      }
    return nodes.map((n) => ({ ...n, x: n.x * sx, y: n.y * sy, ...sz.get(n.id)! }));
  }, [nodes]);
  const byId = useMemo(() => new Map(laid.map((n) => [n.id, n])), [laid]);
  // number the boxes in the order the first step that mentions them
  const order = useMemo(() => {
    const m = new Map<string, number>();
    if (steps) {
      let i = 0;
      steps.forEach((s) => s.active.forEach((id) => { if (!m.has(id)) m.set(id, ++i); }));
    }
    return m;
  }, [steps]);

  const rfNodes: Node[] = useMemo(
    () =>
      laid.map((n) => ({
        id: n.id,
        type: "dn",
        position: { x: n.x, y: n.y },
        data: { label: n.label, order: order.get(n.id) },
        className: "dnode k-" + (n.kind ?? "other") + (active ? (active.has(n.id) ? " active" : " dim") : "") + (sel?.id === n.id ? " sel" : ""),
        draggable: false,
        width: n.w,
        height: n.h,
      })),
    [laid, step, sel, steps, order],
  );
  const rfEdges: Edge[] = useMemo(
    () =>
      edges.flatMap(([s, t, label]) => {
        const a = byId.get(s),
          b = byId.get(t);
        if (!a || !b) return [];
        const on = !active || (active.has(s) && active.has(t));
        const h = sides(a, b, laid);
        return [
          {
            id: s + "-" + t,
            source: s,
            target: t,
            sourceHandle: h.s,
            targetHandle: h.t,
            type: "smoothstep",
            label,
            animated: !!active && on,
            className: "dedge " + (on ? (active ? "on" : "base") : "off"),
            markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16, color: on ? (active ? "var(--accent)" : "var(--edge)") : "var(--edge-dim)" },
            labelBgPadding: [6, 3] as [number, number],
            labelBgBorderRadius: 6,
          },
        ];
      }),
    [edges, step, steps, byId, laid],
  );
  const kinds = [...new Set(nodes.map((n) => n.kind ?? "other"))];
  return (
    <figure className="block diagram">
      <figcaption>
        <span className="tag">Diagram</span> {title} <span className="hint">(click a box{steps ? ", or step through" : ""}; arrows show the direction of flow)</span>
      </figcaption>
      <div style={{ height }} className="dflow">
        <ReactFlow
          nodes={rfNodes}
          edges={rfEdges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          onInit={(inst) => { window.setTimeout(() => inst.fitView({ padding: 0.2 }), 60); window.setTimeout(() => inst.fitView({ padding: 0.2 }), 400); }}
          nodesConnectable={false}
          onNodeClick={(_, n) => setSel(nodes.find((x) => x.id === n.id) ?? null)}
          proOptions={{ hideAttribution: true }}
          minZoom={0.3}
          panOnScroll={false}
          zoomOnScroll={false}
          preventScrolling={false}
        >
          <Background gap={22} size={1.2} />
        </ReactFlow>
      </div>
      <div className="dlegend" aria-label="Legend">
        {kinds.map((k) => (
          <span key={k}>
            <i className={"sw k-" + k} /> {KIND_LABEL[k]}
          </span>
        ))}
        <span>
          <i className="arrow" /> flows to
        </span>
      </div>
      {steps && (
        <>
          <Stepper step={step} total={steps.length} setStep={(n) => { setStep(n); setSel(null); }} speed={2200} />
          <div className="detail step" aria-live="polite">
            <b>Step {step + 1}.</b> {steps[step].text}
          </div>
        </>
      )}
      <div className="detail" aria-live="polite">
        {sel ? (
          <>
            <strong>{sel.label}.</strong> {sel.detail}
          </>
        ) : (
          "Click a box to see what happens there."
        )}
      </div>
    </figure>
  );
}
