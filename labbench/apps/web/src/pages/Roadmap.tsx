import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { ReactFlow, Background, Controls, MiniMap, type Node, type Edge } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { lessons, tracks } from "../lessons";
import { useProgress } from "../store";

export function Roadmap() {
  const nav = useNavigate();
  const completed = useProgress((s) => s.completed);
  const { nodes, edges } = useMemo(() => {
    const nodes: Node[] = [];
    let y = 0;
    const PER = 6;
    tracks.forEach((t) => {
      const ls = lessons.filter((l) => l.meta.track === t);
      nodes.push({ id: "t:" + t, position: { x: -260, y }, data: { label: t }, className: "rm-track", draggable: false, selectable: false });
      ls.forEach((l, i) => {
        const ready = (l.meta.prereqs ?? []).every((p) => completed[p]);
        nodes.push({
          id: l.meta.id,
          position: { x: (i % PER) * 200, y: y + Math.floor(i / PER) * 70 },
          data: { label: l.meta.title },
          className: "rm-node " + (completed[l.meta.id] ? "done" : ready ? "ready" : "locked"),
          draggable: false,
        });
      });
      y += Math.ceil(ls.length / PER) * 70 + 70;
    });
    const ids = new Set(lessons.map((l) => l.meta.id));
    const edges: Edge[] = lessons.flatMap((l) =>
      (l.meta.prereqs ?? []).filter((p) => ids.has(p)).map((p) => ({ id: p + ">" + l.meta.id, source: p, target: l.meta.id, style: { opacity: 0.35 } })),
    );
    return { nodes, edges };
  }, [completed]);
  return (
    <main className="page wide">
      <h1>Roadmap</h1>
      <p className="muted">
        Every lesson and what it builds on. <span className="rm-key done">done</span> <span className="rm-key ready">ready (prerequisites done)</span> <span className="rm-key locked">recommended later</span>. Nothing is locked: click any lesson to open it.
      </p>
      <div className="roadmap">
        <ReactFlow nodes={nodes} edges={edges} fitView minZoom={0.15} onNodeClick={(_, n) => !n.id.startsWith("t:") && nav(`/lesson/${n.id}`)} proOptions={{ hideAttribution: true }} nodesConnectable={false}>
          <Background />
          <Controls showInteractive={false} />
          <MiniMap pannable zoomable />
        </ReactFlow>
      </div>
    </main>
  );
}
