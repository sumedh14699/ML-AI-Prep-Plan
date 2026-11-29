import { useEffect, useMemo, useRef, useState } from "react";
import { makeData, split, accuracy, DATASETS, type DatasetName } from "../../lib/datasets";
import { MLP, type Act } from "../../lib/nn";
import { fmt, linspace, range, sigmoid, clamp } from "../../lib/rng";
import { PlotCanvas, C0, C1 } from "../ui/PlotCanvas";
import { LineChart, Heatmap } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, useLoop, Stepper } from "../ui/Controls";
import { useProgress } from "../../store";

/* ================= Neural network playground ================= */
const FEATS: { id: string; f: (x: number, y: number) => number }[] = [
  { id: "x", f: (x) => x },
  { id: "y", f: (_, y) => y },
  { id: "x²", f: (x) => x * x },
  { id: "y²", f: (_, y) => y * y },
  { id: "x·y", f: (x, y) => x * y },
  { id: "sin x", f: (x) => Math.sin(3 * x) },
  { id: "sin y", f: (_, y) => Math.sin(3 * y) },
];

function Thumb({ vals, size = 34 }: { vals: number[]; size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const n = Math.sqrt(vals.length);
    const cell = size / n;
    vals.forEach((v, k) => {
      const i = k % n,
        j = Math.floor(k / n);
      const p = clamp((v + 1) / 2, 0, 1);
      const col = C0.map((c0, q) => Math.round(c0 + (C1[q] - c0) * p));
      ctx.fillStyle = `rgb(${col.join(",")})`;
      ctx.fillRect(i * cell, j * cell, cell + 1, cell + 1);
    });
  }, [vals, size]);
  return <canvas ref={ref} width={size} height={size} className="thumb" />;
}

export function NNPlayground({ dataset = "circles" }: { dataset?: DatasetName }) {
  const addRun = useProgress((s) => s.addRun);
  const [ds, setDs] = useState<DatasetName>(dataset);
  const [noise, setNoise] = useState(0.08);
  const [on, setOn] = useState<Record<string, boolean>>({ x: true, y: true });
  const [layers, setLayers] = useState<number[]>([4, 2]);
  const [act, setAct] = useState<Act>("tanh");
  const [lr, setLr] = useState(0.03);
  const [l2, setL2] = useState(0);
  const [opt, setOpt] = useState<"sgd" | "momentum" | "adam">("adam");
  const [running, setRunning] = useState(false);
  const [ver, setVer] = useState(0);
  const [hist, setHist] = useState<{ e: number; tr: number; te: number }[]>([]);
  const data = useMemo(() => makeData(ds, 300, noise, 4), [ds, noise]);
  const { train, test } = useMemo(() => split(data, 0.3, 2), [data]);
  const active = FEATS.filter((f) => on[f.id]);
  const fx = (x: number, y: number) => active.map((f) => f.f(x, y));
  const net = useRef<MLP | null>(null);
  const epoch = useRef(0);
  const reset = () => {
    net.current = new MLP([Math.max(1, active.length), ...layers, 1], act, "sigmoid", 7);
    epoch.current = 0;
    setHist([]);
    setVer((v) => v + 1);
  };
  if (!net.current) net.current = new MLP([Math.max(1, active.length), ...layers, 1], act, "sigmoid", 7);
  useEffect(reset, [ds, noise, JSON.stringify(on), JSON.stringify(layers), act]);
  const X = useMemo(() => train.map((p) => fx(p.x, p.y)), [train, ver === 0, JSON.stringify(on)]);
  const lossOf = (pts: typeof train) => {
    let s = 0;
    for (const p of pts) {
      const a = clamp(net.current!.predict(fx(p.x, p.y)), 1e-7, 1 - 1e-7);
      s += -(p.c * Math.log(a) + (1 - p.c) * Math.log(1 - a));
    }
    return s / pts.length;
  };
  useLoop(
    running,
    () => {
      const Y = train.map((p) => p.c);
      for (let i = 0; i < 3; i++) {
        net.current!.train(X, Y, lr, opt, l2);
        epoch.current++;
      }
      setHist((h) => [...h, { e: epoch.current, tr: lossOf(train), te: lossOf(test) }].slice(-500));
      setVer((v) => v + 1);
    },
    24,
  );
  const predict = useMemo(() => {
    const n = net.current!;
    return (x: number, y: number) => n.predict(fx(x, y));
  }, [ver]);
  // neuron thumbnails: activations over a 14x14 grid
  const G = 14;
  const thumbs = useMemo(() => {
    const n = net.current!;
    const per: number[][][] = n.sizes.map((s) => range(s).map(() => [] as number[]));
    for (let j = 0; j < G; j++)
      for (let i = 0; i < G; i++) {
        const x = -1.25 + ((i + 0.5) / G) * 2.5,
          y = 1.25 - ((j + 0.5) / G) * 2.5;
        const { A } = n.forward(fx(x, y));
        A.forEach((a, l) => a.forEach((v, k) => per[l][k].push(l === A.length - 1 ? v * 2 - 1 : act === "sigmoid" || act === "relu" ? clamp(v, 0, 1) * 2 - 1 : v)));
      }
    return per;
  }, [ver]);
  const n = net.current!;
  const colX = (l: number) => 30 + l * (440 / Math.max(1, n.sizes.length - 1));
  const rowY = (l: number, k: number) => 24 + (k + 0.5) * (230 / n.sizes[l]);
  const trainAcc = accuracy(train, predict),
    testAcc = accuracy(test, predict);
  return (
    <LabFrame
      title="Neural network playground"
      actions={<button onClick={() => addRun({ lab: "NN playground", config: { dataset: ds, layers: layers.join("-"), act, lr, l2, opt, features: active.map((a) => a.id).join(" "), epochs: epoch.current }, metrics: { train_acc: trainAcc, test_acc: testAcc } })}>＋ Log run</button>}
    >
      <div className="row">
        <button className="primary" onClick={() => setRunning(!running)}>
          {running ? "⏸ Pause" : "▶ Train"}
        </button>
        <button onClick={() => { setRunning(false); reset(); }}>Reset</button>
        <span className="muted">epoch {epoch.current}</span>
        <Select label="Data" value={ds} options={DATASETS} onChange={setDs} />
        <Select label="Activation" value={act} options={["tanh", "relu", "sigmoid", "linear"] as Act[]} onChange={setAct} />
        <Select label="Optimizer" value={opt} options={["sgd", "momentum", "adam"] as const} onChange={setOpt} />
      </div>
      <div className="nnwrap">
        <svg viewBox="0 0 500 270" className="nnsvg" aria-label="Network diagram">
          {n.W.map((M, l) =>
            M.map((row, j) =>
              row.map((w, i) => (
                <line key={`${l}-${j}-${i}`} x1={colX(l)} y1={rowY(l, i)} x2={colX(l + 1)} y2={rowY(l + 1, j)} stroke={w > 0 ? "#e76f51" : "#2f6fed"} strokeWidth={Math.min(6, 0.3 + Math.abs(w) * 1.5)} opacity={0.6}>
                  <title>weight {fmt(w, 3)}</title>
                </line>
              )),
            ),
          )}
          {n.sizes.map((s, l) =>
            range(s).map((k) => (
              <foreignObject key={`n${l}-${k}`} x={colX(l) - 17} y={rowY(l, k) - 17} width={34} height={34}>
                <Thumb vals={thumbs[l]?.[k] ?? []} />
              </foreignObject>
            )),
          )}
          {n.sizes.map((s, l) => (
            <text key={"t" + l} x={colX(l)} y={12} textAnchor="middle" className="tick">
              {l === 0 ? "inputs" : l === n.sizes.length - 1 ? "output" : `${s} neurons`}
            </text>
          ))}
        </svg>
        <div>
          <PlotCanvas points={train} testPoints={test} predict={predict} size={260} res={40} />
        </div>
      </div>
      <div className="labgrid">
        <div className="controls">
          <div className="chips">
            <span className="muted">Input features:</span>
            {FEATS.map((f) => (
              <Toggle key={f.id} label={f.id} value={!!on[f.id]} onChange={(b) => setOn({ ...on, [f.id]: b })} />
            ))}
          </div>
          <div className="row">
            <span className="muted">Hidden layers:</span>
            {layers.map((sz, i) => (
              <span key={i} className="layerctl">
                <button onClick={() => setLayers(layers.map((s, j) => (j === i ? Math.max(1, s - 1) : s)))}>−</button>
                {sz}
                <button onClick={() => setLayers(layers.map((s, j) => (j === i ? Math.min(8, s + 1) : s)))}>+</button>
              </span>
            ))}
            <button onClick={() => layers.length < 5 && setLayers([...layers, 3])}>＋ layer</button>
            <button onClick={() => layers.length > 0 && setLayers(layers.slice(0, -1))}>− layer</button>
          </div>
          <Slider label="Learning rate" value={lr} min={0.0003} max={1} log onChange={setLr} />
          <Slider label="L2 regularization" value={l2} min={0} max={0.05} step={0.001} onChange={setL2} />
          <Slider label="Noise" value={noise} min={0} max={0.4} step={0.01} onChange={setNoise} />
        </div>
        <div>
          <div className="stats">
            <Stat label="Train acc" value={(trainAcc * 100).toFixed(1) + "%"} />
            <Stat label="Test acc" value={(testAcc * 100).toFixed(1) + "%"} />
            <Stat label="Parameters" value={n.paramCount()} />
          </div>
          {hist.length > 1 && (
            <LineChart
              series={[
                { name: "train loss", pts: hist.map((h) => [h.e, h.tr]) },
                { name: "test loss", pts: hist.map((h) => [h.e, h.te]) },
              ]}
              xLabel="epoch"
              yLabel="loss"
              height={150}
            />
          )}
        </div>
      </div>
      <p className="muted small">Each small square shows what one neuron responds to across the input space. Line colour = weight sign (orange +, blue −), thickness = size.</p>
    </LabFrame>
  );
}

/* ================= Backprop step-through ================= */
export function BackpropViz() {
  const [x1, setX1] = useState(0.05);
  const [x2, setX2] = useState(0.1);
  const [t, setT] = useState(0.01);
  const [lr, setLr] = useState(0.5);
  const [w, setW] = useState([0.15, 0.2, 0.25, 0.3, 0.4, 0.45]); // w1..w6
  const b1 = 0.35,
    b2 = 0.6;
  const [step, setStep] = useState(0);
  const c = useMemo(() => {
    const nh1 = w[0] * x1 + w[1] * x2 + b1,
      nh2 = w[2] * x1 + w[3] * x2 + b1;
    const h1 = sigmoid(nh1),
      h2 = sigmoid(nh2);
    const no = w[4] * h1 + w[5] * h2 + b2;
    const o = sigmoid(no);
    const L = 0.5 * (t - o) ** 2;
    const dL_do = o - t;
    const do_dno = o * (1 - o);
    const d_o = dL_do * do_dno;
    const g5 = d_o * h1,
      g6 = d_o * h2;
    const d_h1 = d_o * w[4] * h1 * (1 - h1),
      d_h2 = d_o * w[5] * h2 * (1 - h2);
    const g1 = d_h1 * x1,
      g2 = d_h1 * x2,
      g3 = d_h2 * x1,
      g4 = d_h2 * x2;
    return { nh1, nh2, h1, h2, no, o, L, dL_do, do_dno, d_o, g: [g1, g2, g3, g4, g5, g6], d_h1, d_h2 };
  }, [w, x1, x2, t]);
  const steps = [
    { hl: ["x1", "x2"], text: `Inputs arrive: x1 = ${x1}, x2 = ${x2}. Target output = ${t}.` },
    { hl: ["h1", "w1", "w2"], text: `Hidden neuron 1 sums its inputs: net_h1 = w1·x1 + w2·x2 + b1 = ${fmt(c.nh1, 4)}, then squashes: h1 = σ(${fmt(c.nh1, 4)}) = ${fmt(c.h1, 4)}.` },
    { hl: ["h2", "w3", "w4"], text: `Hidden neuron 2: net_h2 = ${fmt(c.nh2, 4)}, h2 = σ(net_h2) = ${fmt(c.h2, 4)}.` },
    { hl: ["o", "w5", "w6"], text: `Output: net_o = w5·h1 + w6·h2 + b2 = ${fmt(c.no, 4)}, o = σ(net_o) = ${fmt(c.o, 4)}.` },
    { hl: ["L"], text: `Loss L = ½(target − o)² = ${fmt(c.L, 5)}. Now go backwards: how does each weight affect L?` },
    { hl: ["o", "L"], text: `Chain rule at the output: ∂L/∂o = o − target = ${fmt(c.dL_do, 4)}; ∂o/∂net_o = o(1−o) = ${fmt(c.do_dno, 4)}. Their product δ_o = ${fmt(c.d_o, 5)} is the output's "error signal".` },
    { hl: ["w5", "w6", "h1", "h2"], text: `Output weights: ∂L/∂w5 = δ_o · h1 = ${fmt(c.g[4], 5)}; ∂L/∂w6 = δ_o · h2 = ${fmt(c.g[5], 5)}.` },
    { hl: ["h1", "h2", "w5", "w6"], text: `Send the error back through the weights: δ_h1 = δ_o · w5 · h1(1−h1) = ${fmt(c.d_h1, 6)}; δ_h2 = ${fmt(c.d_h2, 6)}. Each hidden neuron gets blamed in proportion to how much it contributed.` },
    { hl: ["w1", "w2", "w3", "w4", "x1", "x2"], text: `First-layer gradients: ∂L/∂w1 = δ_h1·x1 = ${fmt(c.g[0], 6)}, ∂L/∂w2 = ${fmt(c.g[1], 6)}, ∂L/∂w3 = ${fmt(c.g[2], 6)}, ∂L/∂w4 = ${fmt(c.g[3], 6)}.` },
    { hl: ["w1", "w2", "w3", "w4", "w5", "w6"], text: `Update every weight: w ← w − lr·∂L/∂w (lr = ${lr}). Press "Apply update" and watch the loss shrink on the next forward pass.` },
  ];
  const s = steps[step];
  const hl = new Set(s.hl);
  const node = (id: string, x: number, y: number, label: string, val: string) => (
    <g className={"bpnode " + (hl.has(id) ? "on" : "")}>
      <circle cx={x} cy={y} r={26} />
      <text x={x} y={y - 3} textAnchor="middle">
        {label}
      </text>
      <text x={x} y={y + 12} textAnchor="middle" className="tick">
        {val}
      </text>
    </g>
  );
  const edge = (id: string, xa: number, ya: number, xb: number, yb: number, i: number) => (
    <g className={"bpedge " + (hl.has(id) ? "on" : "")}>
      <line x1={xa} y1={ya} x2={xb} y2={yb} />
      <text x={(xa + xb) / 2} y={(ya + yb) / 2 - 6} textAnchor="middle" className="tick">
        {id}={fmt(w[i], 3)}
        {step >= 6 && ` ∇${fmt(c.g[i], 4)}`}
      </text>
    </g>
  );
  return (
    <LabFrame title="Backpropagation, one number at a time">
      <svg viewBox="0 0 560 230" className="bpsvg" aria-label="2-2-1 network">
        {edge("w1", 70, 60, 270, 60, 0)}
        {edge("w2", 70, 170, 270, 60, 1)}
        {edge("w3", 70, 60, 270, 170, 2)}
        {edge("w4", 70, 170, 270, 170, 3)}
        {edge("w5", 270, 60, 440, 115, 4)}
        {edge("w6", 270, 170, 440, 115, 5)}
        {node("x1", 70, 60, "x1", String(x1))}
        {node("x2", 70, 170, "x2", String(x2))}
        {node("h1", 270, 60, "h1", fmt(c.h1, 3))}
        {node("h2", 270, 170, "h2", fmt(c.h2, 3))}
        {node("o", 440, 115, "o", fmt(c.o, 3))}
        <g className={"bpnode loss " + (hl.has("L") ? "on" : "")}>
          <rect x={495} y={95} width={60} height={40} rx={8} />
          <text x={525} y={112} textAnchor="middle">
            L
          </text>
          <text x={525} y={127} textAnchor="middle" className="tick">
            {fmt(c.L, 4)}
          </text>
        </g>
      </svg>
      <Stepper step={step} total={steps.length} setStep={setStep} speed={2500} />
      <div className="detail step" aria-live="polite">
        {s.text}
      </div>
      <div className="row">
        <button className="primary" onClick={() => { setW(w.map((wi, i) => wi - lr * c.g[i])); setStep(0); }}>
          Apply update (one training step)
        </button>
        <button onClick={() => { setW([0.15, 0.2, 0.25, 0.3, 0.4, 0.45]); setStep(0); }}>Reset weights</button>
      </div>
      <div className="labgrid">
        <div className="controls">
          <Slider label="x1" value={x1} min={-1} max={1} step={0.01} onChange={setX1} />
          <Slider label="x2" value={x2} min={-1} max={1} step={0.01} onChange={setX2} />
        </div>
        <div className="controls">
          <Slider label="target" value={t} min={0} max={1} step={0.01} onChange={setT} />
          <Slider label="learning rate" value={lr} min={0.01} max={5} step={0.01} onChange={setLr} />
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Perceptron ================= */
const GATES: Record<string, number[]> = { AND: [0, 0, 0, 1], OR: [0, 1, 1, 1], NAND: [1, 1, 1, 0], XOR: [0, 1, 1, 0] };
export function PerceptronLab() {
  const [gate, setGate] = useState<"AND" | "OR" | "NAND" | "XOR">("AND");
  const [w1, setW1] = useState(0.2);
  const [w2, setW2] = useState(-0.4);
  const [b, setB] = useState(0.1);
  const [i, setI] = useState(0);
  const [epochErr, setEpochErr] = useState<number[]>([]);
  const X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  const Y = GATES[gate];
  const out = (x: number[]) => (w1 * x[0] + w2 * x[1] + b > 0 ? 1 : 0);
  const errors = X.filter((x, k) => out(x) !== Y[k]).length;
  const learn = () => {
    const x = X[i % 4],
      y = Y[i % 4];
    const e = y - out(x);
    setW1(+(w1 + 0.2 * e * x[0]).toFixed(3));
    setW2(+(w2 + 0.2 * e * x[1]).toFixed(3));
    setB(+(b + 0.2 * e).toFixed(3));
    if (i % 4 === 3) setEpochErr((h) => [...h, errors]);
    setI(i + 1);
  };
  return (
    <LabFrame title="The perceptron: one artificial neuron">
      <div className="labgrid">
        <PlotCanvas
          points={X.map((x, k) => ({ x: x[0] * 1.6 - 0.8, y: x[1] * 1.6 - 0.8, c: Y[k] }))}
          predict={(px, py) => (w1 * ((px + 0.8) / 1.6) + w2 * ((py + 0.8) / 1.6) + b > 0 ? 0.9 : 0.1)}
          highlight={[i % 4]}
          size={260}
        />
        <div className="controls">
          <Seg value={gate} options={["AND", "OR", "NAND", "XOR"] as const} onChange={(g) => { setGate(g); setEpochErr([]); setI(0); }} />
          <Slider label="w1" value={w1} min={-2} max={2} step={0.01} onChange={setW1} />
          <Slider label="w2" value={w2} min={-2} max={2} step={0.01} onChange={setW2} />
          <Slider label="bias b" value={b} min={-2} max={2} step={0.01} onChange={setB} />
          <table className="mini">
            <thead>
              <tr>
                <th>x1</th>
                <th>x2</th>
                <th>target</th>
                <th>output</th>
              </tr>
            </thead>
            <tbody>
              {X.map((x, k) => (
                <tr key={k} className={out(x) === Y[k] ? "ok" : "bad"}>
                  <td>{x[0]}</td>
                  <td>{x[1]}</td>
                  <td>{Y[k]}</td>
                  <td>{out(x)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="row">
            <button className="primary" onClick={learn}>
              Learn from example {(i % 4) + 1}
            </button>
            <button
              onClick={() => {
                let a = w1,
                  c = w2,
                  d = b;
                for (let k = 0; k < 4; k++) {
                  const e = Y[k] - (a * X[k][0] + c * X[k][1] + d > 0 ? 1 : 0);
                  a += 0.2 * e * X[k][0];
                  c += 0.2 * e * X[k][1];
                  d += 0.2 * e;
                }
                setW1(+a.toFixed(3));
                setW2(+c.toFixed(3));
                setB(+d.toFixed(3));
                setEpochErr((h) => [...h, errors]);
                setI(0);
              }}
            >
              Learn a full pass
            </button>
          </div>
          <p className="small">
            Rule: w ← w + 0.2·(target − output)·x. Errors now: <b>{errors}</b>
            {gate === "XOR" && epochErr.length > 3 && " · XOR never reaches 0: no single straight line separates it."}
          </p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Architecture builder ================= */
type Layer =
  | { t: "Conv2d"; out: number; k: number; s: number; p: number }
  | { t: "MaxPool2d"; k: number }
  | { t: "Flatten" }
  | { t: "Linear"; out: number }
  | { t: "ReLU" }
  | { t: "Dropout"; p: number }
  | { t: "BatchNorm" };
const PRESETS: Record<string, { input: [number, number, number]; layers: Layer[] }> = {
  "MLP (digits)": { input: [28, 28, 1], layers: [{ t: "Flatten" }, { t: "Linear", out: 128 }, { t: "ReLU" }, { t: "Linear", out: 10 }] },
  "Small CNN": {
    input: [28, 28, 1],
    layers: [{ t: "Conv2d", out: 16, k: 3, s: 1, p: 1 }, { t: "ReLU" }, { t: "MaxPool2d", k: 2 }, { t: "Conv2d", out: 32, k: 3, s: 1, p: 1 }, { t: "ReLU" }, { t: "MaxPool2d", k: 2 }, { t: "Flatten" }, { t: "Linear", out: 10 }],
  },
  "VGG-style block": {
    input: [64, 64, 3],
    layers: [{ t: "Conv2d", out: 64, k: 3, s: 1, p: 1 }, { t: "BatchNorm" }, { t: "ReLU" }, { t: "Conv2d", out: 64, k: 3, s: 1, p: 1 }, { t: "ReLU" }, { t: "MaxPool2d", k: 2 }, { t: "Flatten" }, { t: "Linear", out: 256 }, { t: "Dropout", p: 0.5 }, { t: "Linear", out: 5 }],
  },
};
export function ArchitectureBuilderLab() {
  const [input, setInput] = useState<[number, number, number]>([28, 28, 1]);
  const [layers, setLayers] = useState<Layer[]>(PRESETS["Small CNN"].layers);
  const rows: { l: Layer; shape: string; params: number; err?: string }[] = [];
  let shape: number[] = [...input];
  let flat = false;
  for (const l of layers) {
    let params = 0,
      err: string | undefined;
    if (l.t === "Conv2d") {
      if (flat) err = "Conv2d needs an image-shaped input, but the data was flattened.";
      else {
        const [H, W, C] = shape;
        const H2 = Math.floor((H + 2 * l.p - l.k) / l.s) + 1,
          W2 = Math.floor((W + 2 * l.p - l.k) / l.s) + 1;
        params = l.k * l.k * C * l.out + l.out;
        if (H2 <= 0) err = "Kernel bigger than image.";
        shape = [H2, W2, l.out];
      }
    } else if (l.t === "MaxPool2d") {
      if (flat) err = "Pooling after Flatten is invalid.";
      else shape = [Math.floor(shape[0] / l.k), Math.floor(shape[1] / l.k), shape[2]];
    } else if (l.t === "Flatten") {
      shape = [shape.reduce((a, b) => a * b, 1)];
      flat = true;
    } else if (l.t === "Linear") {
      if (!flat) err = "Linear expects a flat vector here. Add Flatten first.";
      params = shape[0] * l.out + l.out;
      shape = [l.out];
    } else if (l.t === "BatchNorm") params = 2 * shape[shape.length - 1];
    rows.push({ l, shape: shape.join(" × "), params, err });
  }
  const total = rows.reduce((s, r) => s + r.params, 0);
  const upd = (i: number, patch: Partial<Layer>) => setLayers(layers.map((l, j) => (j === i ? ({ ...l, ...patch } as Layer) : l)));
  const move = (i: number, d: number) => {
    const j = i + d;
    if (j < 0 || j >= layers.length) return;
    const c = [...layers];
    [c[i], c[j]] = [c[j], c[i]];
    setLayers(c);
  };
  const add = (t: Layer["t"]) => {
    const def: Record<Layer["t"], Layer> = { Conv2d: { t: "Conv2d", out: 16, k: 3, s: 1, p: 1 }, MaxPool2d: { t: "MaxPool2d", k: 2 }, Flatten: { t: "Flatten" }, Linear: { t: "Linear", out: 64 }, ReLU: { t: "ReLU" }, Dropout: { t: "Dropout", p: 0.3 }, BatchNorm: { t: "BatchNorm" } };
    setLayers([...layers, def[t]]);
  };
  let inC = input[2],
    flatDim = 0;
  const code = ["import torch.nn as nn", "", "model = nn.Sequential("];
  let sh: number[] = [...input];
  for (const l of layers) {
    if (l.t === "Conv2d") {
      code.push(`    nn.Conv2d(${inC}, ${l.out}, kernel_size=${l.k}, stride=${l.s}, padding=${l.p}),`);
      inC = l.out;
      sh = [Math.floor((sh[0] + 2 * l.p - l.k) / l.s) + 1, Math.floor((sh[1] + 2 * l.p - l.k) / l.s) + 1, l.out];
    } else if (l.t === "MaxPool2d") {
      code.push(`    nn.MaxPool2d(${l.k}),`);
      sh = [Math.floor(sh[0] / l.k), Math.floor(sh[1] / l.k), sh[2]];
    } else if (l.t === "Flatten") {
      code.push("    nn.Flatten(),");
      flatDim = sh.reduce((a, b) => a * b, 1);
    } else if (l.t === "Linear") {
      code.push(`    nn.Linear(${flatDim}, ${l.out}),`);
      flatDim = l.out;
    } else if (l.t === "ReLU") code.push("    nn.ReLU(),");
    else if (l.t === "Dropout") code.push(`    nn.Dropout(${l.p}),`);
    else if (l.t === "BatchNorm") code.push(flatDim ? `    nn.BatchNorm1d(${flatDim}),` : `    nn.BatchNorm2d(${inC}),`);
  }
  code.push(")", `# input tensor shape: (batch, ${input[2]}, ${input[0]}, ${input[1]})`);
  return (
    <LabFrame title="Architecture builder">
      <div className="row">
        {Object.keys(PRESETS).map((k) => (
          <button key={k} onClick={() => { setInput(PRESETS[k].input); setLayers(PRESETS[k].layers); }}>
            {k}
          </button>
        ))}
      </div>
      <div className="row">
        <span className="muted">Input H × W × C:</span>
        {input.map((v, i) => (
          <input key={i} type="number" className="num" value={v} min={1} onChange={(e) => setInput(input.map((x, j) => (j === i ? Math.max(1, +e.target.value) : x)) as [number, number, number])} />
        ))}
      </div>
      <div className="archstack">
        <div className="archrow inputrow">
          <b>Input</b>
          <span>{input.join(" × ")}</span>
          <span />
        </div>
        {rows.map((r, i) => (
          <div key={i} className={"archrow " + (r.err ? "bad" : "")}>
            <b>{r.l.t}</b>
            <span className="archparams">
              {r.l.t === "Conv2d" && (
                <>
                  filters <input type="number" className="num" value={r.l.out} onChange={(e) => upd(i, { out: +e.target.value })} /> k <input type="number" className="num" value={r.l.k} onChange={(e) => upd(i, { k: +e.target.value })} /> stride <input type="number" className="num" value={r.l.s} onChange={(e) => upd(i, { s: Math.max(1, +e.target.value) })} /> pad <input type="number" className="num" value={r.l.p} onChange={(e) => upd(i, { p: +e.target.value })} />
                </>
              )}
              {r.l.t === "MaxPool2d" && (
                <>
                  size <input type="number" className="num" value={r.l.k} onChange={(e) => upd(i, { k: Math.max(1, +e.target.value) })} />
                </>
              )}
              {r.l.t === "Linear" && (
                <>
                  units <input type="number" className="num" value={r.l.out} onChange={(e) => upd(i, { out: Math.max(1, +e.target.value) })} />
                </>
              )}
              {r.l.t === "Dropout" && (
                <>
                  p <input type="number" className="num" step={0.05} value={r.l.p} onChange={(e) => upd(i, { p: +e.target.value })} />
                </>
              )}
            </span>
            <span>→ {r.shape}</span>
            <span className="muted">{r.params.toLocaleString()} params</span>
            <span className="archbtns">
              <button onClick={() => move(i, -1)} aria-label="Move up">↑</button>
              <button onClick={() => move(i, 1)} aria-label="Move down">↓</button>
              <button onClick={() => setLayers(layers.filter((_, j) => j !== i))} aria-label="Remove layer">✕</button>
            </span>
            {r.err && <span className="errline">⚠ {r.err}</span>}
          </div>
        ))}
      </div>
      <div className="row">
        <span className="muted">Add:</span>
        {(["Conv2d", "ReLU", "MaxPool2d", "BatchNorm", "Flatten", "Linear", "Dropout"] as const).map((t) => (
          <button key={t} onClick={() => add(t)}>
            {t}
          </button>
        ))}
      </div>
      <div className="stats">
        <Stat label="Total parameters" value={total.toLocaleString()} />
        <Stat label="Memory for weights (fp32)" value={fmt((total * 4) / 1e6, 2) + " MB"} />
      </div>
      <pre className="out">{code.join("\n")}</pre>
    </LabFrame>
  );
}

/* ================= Optimizer race ================= */
type Surf = "elongated bowl" | "rosenbrock" | "saddle" | "two valleys";
const SURF: Record<Surf, { f: (x: number, y: number) => number; start: [number, number]; range: number }> = {
  "elongated bowl": { f: (x, y) => 0.5 * x * x + 6 * y * y, start: [-2.2, 1.2], range: 2.5 },
  rosenbrock: { f: (x, y) => (1 - x) ** 2 + 8 * (y - x * x) ** 2, start: [-1.6, 2], range: 2.5 },
  saddle: { f: (x, y) => x * x - y * y + 0.15 * y ** 4, start: [-2, 0.02], range: 2.5 },
  "two valleys": { f: (x, y) => (x * x - 1.5) ** 2 + 0.6 * y * y + 0.4 * x, start: [2.2, 1.5], range: 2.5 },
};
export function OptimizerRaceLab() {
  const [surf, setSurf] = useState<Surf>("elongated bowl");
  const [lr, setLr] = useState(0.05);
  const [start, setStart] = useState<[number, number]>(SURF["elongated bowl"].start);
  const [steps, setSteps] = useState(0);
  const [running, setRunning] = useState(false);
  const S = SURF[surf];
  useEffect(() => {
    setStart(S.start);
    setSteps(0);
  }, [surf]);
  const grad = (x: number, y: number): [number, number] => {
    const h = 1e-4;
    return [(S.f(x + h, y) - S.f(x - h, y)) / (2 * h), (S.f(x, y + h) - S.f(x, y - h)) / (2 * h)];
  };
  const paths = useMemo(() => {
    const out: Record<string, [number, number][]> = {};
    const run = (name: string, upd: (p: [number, number], g: [number, number], st: any, t: number) => [number, number]) => {
      let p: [number, number] = [...start];
      const st: any = { m: [0, 0], v: [0, 0] };
      const path: [number, number][] = [p];
      for (let t = 1; t <= 300; t++) {
        const g = grad(p[0], p[1]);
        p = upd(p, g, st, t);
        if (!isFinite(p[0]) || Math.abs(p[0]) > 50 || Math.abs(p[1]) > 50) break;
        path.push(p);
      }
      out[name] = path;
    };
    run("SGD", (p, g) => [p[0] - lr * g[0], p[1] - lr * g[1]]);
    run("Momentum", (p, g, st) => {
      st.m = [0.9 * st.m[0] + g[0], 0.9 * st.m[1] + g[1]];
      return [p[0] - lr * st.m[0], p[1] - lr * st.m[1]];
    });
    run("RMSProp", (p, g, st) => {
      st.v = [0.9 * st.v[0] + 0.1 * g[0] ** 2, 0.9 * st.v[1] + 0.1 * g[1] ** 2];
      return [p[0] - (lr * g[0]) / (Math.sqrt(st.v[0]) + 1e-8), p[1] - (lr * g[1]) / (Math.sqrt(st.v[1]) + 1e-8)];
    });
    run("Adam", (p, g, st, t) => {
      st.m = [0.9 * st.m[0] + 0.1 * g[0], 0.9 * st.m[1] + 0.1 * g[1]];
      st.v = [0.999 * st.v[0] + 0.001 * g[0] ** 2, 0.999 * st.v[1] + 0.001 * g[1] ** 2];
      const mh = st.m.map((m: number) => m / (1 - 0.9 ** t)),
        vh = st.v.map((v: number) => v / (1 - 0.999 ** t));
      return [p[0] - (lr * mh[0]) / (Math.sqrt(vh[0]) + 1e-8), p[1] - (lr * mh[1]) / (Math.sqrt(vh[1]) + 1e-8)];
    });
    return out;
  }, [surf, lr, start]);
  useLoop(running, () => setSteps((s) => (s >= 300 ? (setRunning(false), s) : s + 2)), 30);
  const ref = useRef<HTMLCanvasElement>(null);
  const SZ = 340;
  const COL: Record<string, string> = { SGD: "#d1453b", Momentum: "#2f6fed", RMSProp: "#2d9a4b", Adam: "#9b5de5" };
  const toPx = (x: number, y: number) => [((x + S.range) / (2 * S.range)) * SZ, (1 - (y + S.range) / (2 * S.range)) * SZ];
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const n = 70;
    const vals: number[] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) vals.push(S.f(-S.range + ((i + 0.5) / n) * 2 * S.range, S.range - ((j + 0.5) / n) * 2 * S.range));
    const lo = Math.min(...vals),
      hi = Math.max(...vals);
    vals.forEach((v, k) => {
      const t = Math.log1p(v - lo) / Math.log1p(hi - lo);
      ctx.fillStyle = `hsl(${210 - t * 170},55%,${88 - t * 40}%)`;
      ctx.fillRect(((k % n) * SZ) / n, (Math.floor(k / n) * SZ) / n, SZ / n + 1, SZ / n + 1);
    });
    for (const [name, path] of Object.entries(paths)) {
      ctx.strokeStyle = COL[name];
      ctx.lineWidth = 2;
      ctx.beginPath();
      path.slice(0, steps + 1).forEach((p, i) => {
        const [x, y] = toPx(p[0], p[1]);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
      const last = path[Math.min(steps, path.length - 1)];
      const [x, y] = toPx(last[0], last[1]);
      ctx.fillStyle = COL[name];
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 7);
      ctx.fill();
    }
    const [sx, sy] = toPx(start[0], start[1]);
    ctx.strokeStyle = "#000";
    ctx.strokeRect(sx - 5, sy - 5, 10, 10);
  }, [paths, steps, surf]);
  return (
    <LabFrame title="Optimizer race on a loss landscape">
      <div className="labgrid">
        <div>
          <canvas
            ref={ref}
            width={SZ}
            height={SZ}
            className="plotcanvas"
            style={{ cursor: "crosshair" }}
            onClick={(e) => {
              const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
              setStart([((e.clientX - r.left) / r.width) * 2 * S.range - S.range, S.range - ((e.clientY - r.top) / r.height) * 2 * S.range]);
              setSteps(0);
            }}
            aria-label="Loss landscape. Click to choose a starting point."
          />
          <p className="muted small">Click anywhere to start from there. Blue = low loss.</p>
        </div>
        <div className="controls">
          <Select label="Landscape" value={surf} options={Object.keys(SURF) as Surf[]} onChange={setSurf} />
          <Slider label="Learning rate" value={lr} min={0.001} max={0.5} log onChange={(v) => { setLr(v); setSteps(0); }} />
          <div className="row">
            <button className="primary" onClick={() => { if (steps >= 300) setSteps(0); setRunning(!running); }}>
              {running ? "⏸ Pause" : "▶ Race"}
            </button>
            <button onClick={() => setSteps(0)}>Restart</button>
            <span className="muted">step {steps}</span>
          </div>
          <table className="mini">
            <tbody>
              {Object.entries(paths).map(([name, p]) => {
                const last = p[Math.min(steps, p.length - 1)];
                return (
                  <tr key={name}>
                    <td>
                      <i className="dot" style={{ background: COL[name] }} /> {name}
                    </td>
                    <td>loss {fmt(S.f(last[0], last[1]), 3)}</td>
                    <td>{p.length < 301 && steps >= p.length - 1 ? "diverged" : ""}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted small">SGD zig-zags across narrow valleys. Momentum builds speed along them. RMSProp and Adam rescale each direction so steep and flat directions move at similar speeds.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= 1D gradient descent / learning rate ================= */
export function GradientDescentLab() {
  const [fn, setFn] = useState<"bowl" | "bumpy">("bowl");
  const [lr, setLr] = useState(0.1);
  const [x0, setX0] = useState(2.5);
  const [n, setN] = useState(20);
  const f = fn === "bowl" ? (x: number) => x * x : (x: number) => 0.25 * x ** 4 - x * x + 0.3 * x + 1.2;
  const df = (x: number) => (f(x + 1e-5) - f(x - 1e-5)) / 2e-5;
  const path: number[] = [x0];
  for (let i = 0; i < n; i++) {
    const x = path[path.length - 1];
    const nx = x - lr * df(x);
    if (!isFinite(nx) || Math.abs(nx) > 1e3) break;
    path.push(nx);
  }
  const last = path[path.length - 1];
  const diverged = path.length < n + 1 || Math.abs(last) > 3.2;
  const osc = path.length > 3 && Math.sign(path[path.length - 1]) !== Math.sign(path[path.length - 2]) && !diverged;
  const xs = linspace(-3, 3, 200);
  return (
    <LabFrame title="Gradient descent and the learning rate">
      <div className="labgrid">
        <div>
          <LineChart
            series={[
              { name: "loss curve", pts: xs.map((x) => [x, f(x)]), color: "var(--muted)" },
              { name: "steps", pts: path.filter((x) => Math.abs(x) <= 3).map((x) => [x, f(x)] as [number, number]), color: "var(--c-model)" },
              { name: "positions", pts: path.filter((x) => Math.abs(x) <= 3).map((x) => [x, f(x)] as [number, number]), dots: true, color: "var(--c-model)" },
            ]}
            xLabel="parameter w"
            yLabel="loss"
            yDomain={[0, 9]}
            height={220}
          />
          <LineChart series={[{ name: "loss per step", pts: path.map((x, i) => [i, Math.min(f(x), 50)]) }]} xLabel="step" yLabel="loss" height={140} />
        </div>
        <div className="controls">
          <Seg value={fn} options={["bowl", "bumpy"] as const} onChange={setFn} />
          <Slider label="Learning rate" value={lr} min={0.001} max={1.2} log onChange={setLr} />
          <Slider label="Starting w" value={x0} min={-2.9} max={2.9} step={0.05} onChange={setX0} />
          <Slider label="Steps" value={n} min={1} max={100} step={1} onChange={setN} />
          <Stat label="Outcome" value={diverged ? "diverged (too big)" : osc ? "oscillating" : Math.abs(df(last)) < 0.01 ? "converged" : "still walking (too small?)"} tone={diverged ? "bad" : osc ? "warn" : "ok"} />
          <p className="muted small">Update: w ← w − lr · slope. On the bowl, lr above 1.0 overshoots further each step. On the bumpy curve the starting point decides which valley (local minimum) you end in.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Convolution ================= */
const KERNELS: Record<string, number[]> = {
  "vertical edge": [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  "horizontal edge": [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  blur: [1, 1, 1, 1, 1, 1, 1, 1, 1].map((v) => v / 9),
  sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  identity: [0, 0, 0, 0, 1, 0, 0, 0, 0],
  "diagonal ↘": [2, -1, -1, -1, 2, -1, -1, -1, 2],
};
const IMGS: Record<string, (i: number, j: number) => number> = {
  square: (i, j) => (i >= 3 && i <= 8 && j >= 3 && j <= 8 ? 1 : 0),
  "letter T": (i, j) => ((i === 2 && j >= 2 && j <= 9) || (j === 5 || j === 6) && i >= 2 && i <= 9 ? 1 : 0),
  diagonal: (i, j) => (Math.abs(i - j) <= 1 ? 1 : 0),
  circle: (i, j) => (Math.abs(Math.hypot(i - 5.5, j - 5.5) - 3.5) < 1 ? 1 : 0),
};
export function ConvViz() {
  const N = 12;
  const [img, setImg] = useState<number[]>(() => range(N * N).map((k) => IMGS.square(Math.floor(k / N), k % N)));
  const [kern, setKern] = useState<number[]>(KERNELS["vertical edge"]);
  const [stride, setStride] = useState(1);
  const [pad, setPad] = useState(0);
  const [relu, setRelu] = useState(false);
  const [pos, setPos] = useState(0);
  const P = N + 2 * pad;
  const px = (i: number, j: number) => (i < pad || j < pad || i >= N + pad || j >= N + pad ? 0 : img[(i - pad) * N + (j - pad)]);
  const O = Math.floor((P - 3) / stride) + 1;
  const out = range(O).map((oi) =>
    range(O).map((oj) => {
      let s = 0;
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += kern[a * 3 + b] * px(oi * stride + a, oj * stride + b);
      return relu ? Math.max(0, s) : s;
    }),
  );
  const pool = range(Math.floor(O / 2)).map((i) => range(Math.floor(O / 2)).map((j) => Math.max(out[2 * i][2 * j], out[2 * i + 1][2 * j], out[2 * i][2 * j + 1], out[2 * i + 1][2 * j + 1])));
  const p = Math.min(pos, O * O - 1);
  const oi = Math.floor(p / O),
    oj = p % O;
  const terms = range(9).map((k) => ({ w: kern[k], v: px(oi * stride + Math.floor(k / 3), oj * stride + (k % 3)) }));
  return (
    <LabFrame title="Convolution: sliding a filter over an image">
      <div className="row">
        <span className="muted">Image:</span>
        {Object.keys(IMGS).map((k) => (
          <button key={k} onClick={() => setImg(range(N * N).map((q) => IMGS[k](Math.floor(q / N), q % N)))}>
            {k}
          </button>
        ))}
        <button onClick={() => setImg(range(N * N).map(() => 0))}>clear</button>
      </div>
      <div className="convwrap">
        <div>
          <small className="muted">Input (click pixels){pad ? ", with zero padding" : ""}</small>
          <div className="pxgrid" style={{ gridTemplateColumns: `repeat(${P}, 1fr)` }}>
            {range(P * P).map((k) => {
              const i = Math.floor(k / P),
                j = k % P;
              const inWin = i >= oi * stride && i < oi * stride + 3 && j >= oj * stride && j < oj * stride + 3;
              const isPad = i < pad || j < pad || i >= N + pad || j >= N + pad;
              return (
                <span
                  key={k}
                  className={"px " + (inWin ? "win " : "") + (isPad ? "pad" : "")}
                  style={{ background: px(i, j) ? "var(--fg)" : undefined }}
                  onClick={() => !isPad && setImg(img.map((v, q) => (q === (i - pad) * N + (j - pad) ? 1 - v : v)))}
                />
              );
            })}
          </div>
        </div>
        <div>
          <small className="muted">3×3 kernel (edit)</small>
          <div className="kgrid">
            {kern.map((v, k) => (
              <input key={k} type="number" step={0.1} value={+v.toFixed(2)} onChange={(e) => setKern(kern.map((x, q) => (q === k ? +e.target.value : x)))} aria-label={`kernel ${k}`} />
            ))}
          </div>
          <select value="" onChange={(e) => e.target.value && setKern(KERNELS[e.target.value])} aria-label="Kernel preset">
            <option value="">Preset…</option>
            {Object.keys(KERNELS).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </div>
        <div>
          <small className="muted">
            Feature map {O}×{O} (click a cell)
          </small>
          <Heatmap data={out} diverging digits={1} showValues={O <= 12} onCell={(r, c) => setPos(r * O + c)} />
        </div>
        <div>
          <small className="muted">After 2×2 max-pool</small>
          {pool.length > 0 && <Heatmap data={pool} diverging digits={1} />}
        </div>
      </div>
      <div className="detail step">
        Output[{oi},{oj}] = {terms.filter((t) => t.v).map((t) => `${fmt(t.w, 2)}×${t.v}`).join(" + ") || "0"} = <b>{fmt(out[oi]?.[oj] ?? 0, 2)}</b>
      </div>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Window position" value={p} min={0} max={O * O - 1} step={1} onChange={setPos} />
          <Toggle label="Apply ReLU (keep only positive responses)" value={relu} onChange={setRelu} />
        </div>
        <div className="controls">
          <Slider label="Stride" value={stride} min={1} max={3} step={1} onChange={(v) => { setStride(v); setPos(0); }} />
          <Slider label="Padding" value={pad} min={0} max={2} step={1} onChange={(v) => { setPad(v); setPos(0); }} />
          <p className="muted small">
            Output size = ⌊(N + 2·pad − k) / stride⌋ + 1 = ⌊({N} + {2 * pad} − 3) / {stride}⌋ + 1 = {O}
          </p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= RNN / LSTM ================= */
export function RNNViz() {
  const [tab, setTab] = useState<"simple RNN" | "vanishing gradients" | "LSTM gates">("simple RNN");
  const [w, setW] = useState(0.8);
  const [u, setU] = useState(1);
  const [seq, setSeq] = useState("1 0 0 0 1 0 0 0 0 0");
  const [fG, setFG] = useState(0.95);
  const [iG, setIG] = useState(0.5);
  const [oG, setOG] = useState(0.8);
  const xs = seq.split(/[\s,]+/).map(Number).filter((v) => !isNaN(v)).slice(0, 20);
  const hs: number[] = [];
  let h = 0;
  for (const x of xs) {
    h = Math.tanh(w * h + u * x);
    hs.push(h);
  }
  const T = 30;
  const grads = range(T).map((k) => {
    let g = 1;
    let hh = 0.3;
    for (let t = 0; t < k; t++) {
      hh = Math.tanh(w * hh + 0.2);
      g *= w * (1 - hh * hh);
    }
    return [k, Math.abs(g)] as [number, number];
  });
  const cs: number[] = [];
  const ho: number[] = [];
  let c = 0;
  for (const x of xs) {
    c = fG * c + iG * x;
    cs.push(c);
    ho.push(oG * Math.tanh(c));
  }
  return (
    <LabFrame title="Recurrent networks: memory through time">
      <Seg value={tab} options={["simple RNN", "vanishing gradients", "LSTM gates"] as const} onChange={setTab} />
      <label className="select">
        <span>Input sequence (numbers)</span>
        <input value={seq} onChange={(e) => setSeq(e.target.value)} />
      </label>
      {tab === "simple RNN" && (
        <>
          <div className="unroll">
            {xs.map((x, t) => (
              <div key={t} className="cell">
                <small>t={t}</small>
                <div className="hbar">
                  <span style={{ height: `${Math.abs(hs[t]) * 100}%`, background: hs[t] >= 0 ? "var(--c-model)" : "var(--accent)" }} />
                </div>
                <small>h={hs[t].toFixed(2)}</small>
                <b>x={x}</b>
              </div>
            ))}
          </div>
          <p className="small">h_t = tanh(w · h_(t−1) + u · x_t). The same w and u are reused at every step. The bar shows the memory h after reading each input.</p>
          <div className="labgrid">
            <Slider label="w (memory weight)" value={w} min={-1.5} max={1.5} step={0.01} onChange={setW} />
            <Slider label="u (input weight)" value={u} min={-2} max={2} step={0.01} onChange={setU} />
          </div>
        </>
      )}
      {tab === "vanishing gradients" && (
        <>
          <LineChart series={[{ name: "|∂h_T/∂h_t|", pts: grads }]} xLabel="steps back in time" yLabel="gradient size (log)" logY height={220} />
          <Slider label="w (recurrent weight)" value={w} min={0.1} max={3} step={0.01} onChange={setW} />
          <p className="small">The gradient through k steps is a product of k factors w · tanh′. Below 1 it shrinks exponentially (vanishing: the network cannot learn long-range links). Well above 1 it can grow (exploding: fix with gradient clipping).</p>
        </>
      )}
      {tab === "LSTM gates" && (
        <>
          <LineChart series={[{ name: "cell state c", pts: cs.map((v, t) => [t, v]) }, { name: "output h", pts: ho.map((v, t) => [t, v]) }, { name: "input x", pts: xs.map((v, t) => [t, v]), dots: true, color: "var(--muted)" }]} xLabel="time step" yLabel="value" height={210} />
          <div className="labgrid">
            <div className="controls">
              <Slider label="forget gate f (keep old memory)" value={fG} min={0} max={1} step={0.01} onChange={setFG} />
              <Slider label="input gate i (write new info)" value={iG} min={0} max={1} step={0.01} onChange={setIG} />
              <Slider label="output gate o (reveal memory)" value={oG} min={0} max={1} step={0.01} onChange={setOG} />
            </div>
            <p className="small">c_t = f · c_(t−1) + i · x_t, h_t = o · tanh(c_t). With f near 1 the cell state is a conveyor belt that carries information many steps unchanged, and gradients flow along it without vanishing. In a real LSTM the gates are small neural nets that decide f, i, o per step.</p>
          </div>
        </>
      )}
    </LabFrame>
  );
}
