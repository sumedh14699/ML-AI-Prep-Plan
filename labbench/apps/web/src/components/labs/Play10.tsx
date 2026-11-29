import { useState } from "react";
import { fmt, range, linspace } from "../../lib/rng";
import { LineChart } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= 2x2 matrix as a transformation ================= */
const PRESETS: Record<string, [number, number, number, number]> = {
  identity: [1, 0, 0, 1],
  "rotate 30°": [0.87, -0.5, 0.5, 0.87],
  "stretch x": [1.8, 0, 0, 1],
  shear: [1, 0.8, 0, 1],
  reflect: [-1, 0, 0, 1],
  "squash (singular)": [1, 1, 0.5, 0.5],
};
export function MatrixTransformLab() {
  const [m, setM] = useState<[number, number, number, number]>([1, 0.5, 0, 1]);
  const [a, b, c, d] = m;
  const set = (i: number, v: number) => setM((p) => p.map((x, k) => (k === i ? v : x)) as [number, number, number, number]);
  const det = a * d - b * c,
    tr = a + d,
    disc = tr * tr - 4 * det;
  const S = 40,
    O = 120;
  const T = (x: number, y: number): [number, number] => [O + S * (a * x + b * y), O - S * (c * x + d * y)];
  const sq = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => T(x, y).join(",")).join(" ");
  const eig = disc >= 0 ? `${fmt((tr + Math.sqrt(disc)) / 2, 2)} and ${fmt((tr - Math.sqrt(disc)) / 2, 2)}` : `complex (rotation, |λ| = ${fmt(Math.sqrt(det), 2)})`;
  return (
    <LabFrame title="A matrix is a machine that moves the plane">
      <div className="labgrid">
        <div className="controls">
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            {Object.entries(PRESETS).map(([n, v]) => <button key={n} className="btn small" onClick={() => setM(v)}>{n}</button>)}
          </div>
          <Slider label="a (x → x)" value={a} min={-2} max={2} step={0.05} onChange={(v) => set(0, v)} />
          <Slider label="b (y → x)" value={b} min={-2} max={2} step={0.05} onChange={(v) => set(1, v)} />
          <Slider label="c (x → y)" value={c} min={-2} max={2} step={0.05} onChange={(v) => set(2, v)} />
          <Slider label="d (y → y)" value={d} min={-2} max={2} step={0.05} onChange={(v) => set(3, v)} />
        </div>
        <div>
          <svg viewBox="0 0 240 240" style={{ width: "100%", maxWidth: 340 }}>
            {range(9).map((i) => <line key={"gx" + i} x1={O + S * (i - 4)} x2={O + S * (i - 4)} y1={0} y2={240} stroke="currentColor" strokeOpacity={0.1} />)}
            {range(9).map((i) => <line key={"gy" + i} y1={O + S * (i - 4)} y2={O + S * (i - 4)} x1={0} x2={240} stroke="currentColor" strokeOpacity={0.1} />)}
            {range(11).map((i) => { const u = i - 5; const [x1, y1] = T(u, -5), [x2, y2] = T(u, 5); return <line key={"tx" + i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#2f6fed" strokeOpacity={0.25} />; })}
            {range(11).map((i) => { const u = i - 5; const [x1, y1] = T(-5, u), [x2, y2] = T(5, u); return <line key={"ty" + i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#2f6fed" strokeOpacity={0.25} />; })}
            <polygon points={sq} fill="#e76f51" fillOpacity={0.35} stroke="#e76f51" strokeWidth={2} />
            <line x1={O} y1={O} x2={T(1, 0)[0]} y2={T(1, 0)[1]} stroke="#2a9d8f" strokeWidth={3} />
            <line x1={O} y1={O} x2={T(0, 1)[0]} y2={T(0, 1)[1]} stroke="#9b5de5" strokeWidth={3} />
          </svg>
          <div className="stats">
            <Stat label="Determinant (area scale)" value={fmt(det, 2)} tone={Math.abs(det) < 0.05 ? "bad" : "ok"} />
            <Stat label="Eigenvalues" value={eig} />
            <Stat label="Invertible?" value={Math.abs(det) < 0.05 ? "no: squashed flat" : det < 0 ? "yes, flips orientation" : "yes"} tone={Math.abs(det) < 0.05 ? "bad" : "ok"} />
          </div>
          <p className="muted small">Columns of the matrix are where the green and purple basis arrows land. The orange square shows the area change (the determinant). A determinant of 0 collapses the plane onto a line, which is why such a matrix cannot be inverted.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= NumPy broadcasting ================= */
const SHAPES = ["(3, 4)", "(4,)", "(3, 1)", "(1, 4)", "(5, 3, 4)", "(2, 3)", "(3,)", "()"];
const parse = (s: string) => (s === "()" ? [] : s.replace(/[() ]/g, "").split(",").filter(Boolean).map(Number));
export function BroadcastLab() {
  const [sa, setSa] = useState("(3, 4)");
  const [sb, setSb] = useState("(4,)");
  const A = parse(sa),
    B = parse(sb);
  const n = Math.max(A.length, B.length);
  const pa = [...Array(n - A.length).fill(null), ...A],
    pb = [...Array(n - B.length).fill(null), ...B];
  const res = range(n).map((i) => {
    const x = pa[i],
      y = pb[i];
    if (x === null) return { x, y, out: y, ok: true };
    if (y === null) return { x, y, out: x, ok: true };
    if (x === y) return { x, y, out: x, ok: true };
    if (x === 1) return { x, y, out: y, ok: true };
    if (y === 1) return { x, y, out: x, ok: true };
    return { x, y, out: NaN, ok: false };
  });
  const ok = res.every((r) => r.ok);
  return (
    <LabFrame title="Will these two arrays broadcast? Align shapes from the right">
      <div className="labgrid">
        <div className="controls">
          <Select label="Shape of a" value={sa} options={SHAPES} onChange={setSa} />
          <Select label="Shape of b" value={sb} options={SHAPES} onChange={setSb} />
        </div>
        <div>
          <table className="datatable" style={{ fontFamily: "monospace", textAlign: "center", fontSize: 14 }}>
            <tbody>
              <tr><td align="left">a</td>{pa.map((v, i) => <td key={i} style={{ opacity: v === null ? 0.3 : 1 }}>{v === null ? "·" : v}</td>)}</tr>
              <tr><td align="left">b</td>{pb.map((v, i) => <td key={i} style={{ opacity: v === null ? 0.3 : 1 }}>{v === null ? "·" : v}</td>)}</tr>
              <tr><td align="left">result</td>{res.map((r, i) => <td key={i} style={{ color: r.ok ? "#2a9d8f" : "#e76f51", fontWeight: 700 }}>{r.ok ? r.out : "✗"}</td>)}</tr>
            </tbody>
          </table>
          <div className="stats">
            <Stat label="a + b" value={ok ? `shape (${res.map((r) => r.out).join(", ")}${res.length === 1 ? "," : ""})` : "ValueError: shapes do not match"} tone={ok ? "ok" : "bad"} />
          </div>
          <p className="muted small">Rule: compare dimensions from the last backwards. Each pair must be equal or contain a 1 (which is stretched); missing leading dimensions count as 1. So (3, 4) + (4,) works, but (3, 4) + (3,) does not: you would need b[:, None] to make it (3, 1).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Retrieval metrics ================= */
export function RecallAtKLab() {
  const [rel, setRel] = useState<boolean[]>([false, true, false, false, true, false, false, false, false, false]);
  const [R, setR] = useState(3);
  const [k, setK] = useState(5);
  const found = rel.filter(Boolean).length;
  const total = Math.max(R, found);
  const topk = rel.slice(0, k);
  const hits = topk.filter(Boolean).length;
  const first = rel.findIndex(Boolean);
  const dcg = topk.reduce((s, r, i) => s + (r ? 1 / Math.log2(i + 2) : 0), 0);
  const ideal = range(Math.min(k, total)).reduce((s, i) => s + 1 / Math.log2(i + 2), 0);
  return (
    <LabFrame title="Score a retriever: recall, precision, MRR and nDCG">
      <div className="labgrid">
        <div className="controls">
          <p className="muted small" style={{ margin: 0 }}>Click a rank to mark the chunk as relevant.</p>
          <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
            {rel.map((r, i) => (
              <button key={i} className={"btn small" + (r ? " primary" : "")} style={{ opacity: i < k ? 1 : 0.45 }} onClick={() => setRel((p) => p.map((x, j) => (j === i ? !x : x)))}>#{i + 1}</button>
            ))}
          </div>
          <Slider label="Relevant chunks that exist in total" value={R} min={1} max={10} step={1} onChange={setR} />
          <Slider label="k (chunks passed to the model)" value={k} min={1} max={10} step={1} onChange={setK} />
        </div>
        <div>
          <div className="stats">
            <Stat label={`Recall@${k}`} value={fmt(hits / total, 2)} tone={hits / total >= 0.8 ? "ok" : hits / total < 0.4 ? "bad" : "warn"} />
            <Stat label={`Precision@${k}`} value={fmt(hits / k, 2)} />
            <Stat label="MRR (first hit)" value={first >= 0 ? fmt(1 / (first + 1), 2) : "0"} />
            <Stat label={`nDCG@${k}`} value={ideal ? fmt(dcg / ideal, 2) : "0"} />
          </div>
          <p className="muted small">Recall asks "did the answer make it into the prompt?", precision asks "how much of the prompt is noise?". MRR rewards ranking the first good chunk high; nDCG rewards putting all relevant chunks near the top. Raising k trades precision for recall, so pick k from your context budget.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Fairness: one threshold vs group thresholds ================= */
const erf = (x: number) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; };
const cdf = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
export function FairnessThresholdLab() {
  const [gap, setGap] = useState(0.5);
  const [t, setT] = useState(0.5);
  const [tb, setTb] = useState(0.5);
  const [split, setSplit] = useState(false);
  const [prevB, setPrevB] = useState(0.3);
  const grp = [
    { n: "group A", mp: 1, mn: 0, prev: 0.3, t },
    { n: "group B", mp: 1 - gap, mn: -gap, prev: prevB, t: split ? tb : t },
  ];
  const rates = grp.map((g) => ({ ...g, tpr: 1 - cdf(g.t - g.mp), fpr: 1 - cdf(g.t - g.mn), sel: 0 }));
  rates.forEach((r) => (r.sel = r.prev * r.tpr + (1 - r.prev) * r.fpr));
  const roc = (g: (typeof grp)[number]) => linspace(-3, 4, 60).map((x) => [1 - cdf(x - g.mn), 1 - cdf(x - g.mp)] as [number, number]);
  return (
    <LabFrame title="One threshold, two groups: who gets missed and who gets flagged?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Score shift for group B (data bias)" value={gap} min={0} max={1.2} step={0.05} onChange={setGap} />
          <Slider label="Group B share of true positives" value={prevB} min={0.05} max={0.6} step={0.05} onChange={setPrevB} />
          <Slider label={split ? "Threshold for group A" : "Threshold for everyone"} value={t} min={-0.5} max={1.5} step={0.05} onChange={setT} />
          <label className="toggle"><input type="checkbox" checked={split} onChange={(e) => setSplit(e.target.checked)} /> Use a separate threshold for group B</label>
          {split && <Slider label="Threshold for group B" value={tb} min={-0.5} max={1.5} step={0.05} onChange={setTb} />}
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="false-positive rate"
            yLabel="true-positive rate"
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            series={[
              { name: "A curve", pts: roc(grp[0]), color: "var(--c-model)" },
              { name: "B curve", pts: roc(grp[1]), color: "var(--c-loss)" },
              { name: "A now", pts: [[rates[0].fpr, rates[0].tpr]], color: "var(--c-model)", dots: true, width: 0 },
              { name: "B now", pts: [[rates[1].fpr, rates[1].tpr]], color: "var(--c-loss)", dots: true, width: 0 },
            ]}
          />
          <div className="stats">
            {rates.map((r) => (
              <Stat key={r.n} label={`${r.n}: caught / false alarms`} value={`${fmt(r.tpr * 100, 0)}% / ${fmt(r.fpr * 100, 0)}%`} />
            ))}
            <Stat label="Gap in catch rate" value={fmt(Math.abs(rates[0].tpr - rates[1].tpr) * 100, 0) + " pts"} tone={Math.abs(rates[0].tpr - rates[1].tpr) < 0.05 ? "ok" : "bad"} />
            <Stat label="Gap in flag rate" value={fmt(Math.abs(rates[0].sel - rates[1].sel) * 100, 0) + " pts"} />
          </div>
          <p className="muted small">If scores are biased for one group, a single threshold gives that group a lower catch rate at the same false-alarm rate. Separate thresholds can equalise one error rate, but cannot fix all of them at once when base rates differ, and may be illegal or inappropriate in some settings. Fixing the data or the features is usually better.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Serving: batching and latency ================= */
export function BatchingLab() {
  const [rate, setRate] = useState(20);
  const [s0, setS0] = useState(40);
  const [k, setK] = useState(6);
  const [maxWait, setMaxWait] = useState(30);
  const [b, setB] = useState(8);
  const model = (bb: number) => {
    const svc = s0 + k * bb; // ms per batch
    const capacity = (bb / svc) * 1000; // req/s
    const rho = rate / capacity;
    const fill = Math.min(maxWait, ((bb - 1) / Math.max(rate, 0.01)) * 1000 / 2);
    const queue = rho < 1 ? (rho / (1 - rho)) * (svc / 2) : Infinity;
    return { svc, capacity, rho, latency: fill + svc + queue };
  };
  const now = model(b);
  const sizes = range(32).map((i) => i + 1);
  const lat = sizes.map((s) => [s, Math.min(model(s).latency, 2000)] as [number, number]);
  const cap = sizes.map((s) => [s, model(s).capacity] as [number, number]);
  return (
    <LabFrame title="Batching requests: throughput vs latency on one model server">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Incoming requests" value={rate} min={1} max={200} step={1} unit=" /s" onChange={setRate} />
          <Slider label="Fixed cost per batch" value={s0} min={1} max={200} step={1} unit=" ms" onChange={setS0} />
          <Slider label="Extra cost per item" value={k} min={0.5} max={30} step={0.5} unit=" ms" onChange={setK} />
          <Slider label="Max wait to fill a batch" value={maxWait} min={0} max={200} step={5} unit=" ms" onChange={setMaxWait} />
          <Slider label="Batch size" value={b} min={1} max={32} step={1} onChange={setB} />
        </div>
        <div>
          <LineChart height={170} xLabel="batch size" yLabel="latency (ms, capped)" series={[{ name: "typical latency", pts: lat, color: "var(--c-loss)" }]} vLines={[{ x: b, label: "now" }]} />
          <LineChart height={130} xLabel="batch size" yLabel="capacity (req/s)" series={[{ name: "capacity", pts: cap, color: "var(--c-data)" }]} hLines={[{ y: rate, label: "demand", color: "var(--muted)" }]} vLines={[{ x: b, label: "now" }]} />
          <div className="stats">
            <Stat label="Capacity" value={fmt(now.capacity, 0) + " req/s"} tone={now.rho < 0.8 ? "ok" : now.rho < 1 ? "warn" : "bad"} />
            <Stat label="Load" value={fmt(now.rho * 100, 0) + "%"} tone={now.rho < 0.8 ? "ok" : "bad"} />
            <Stat label="Typical latency" value={isFinite(now.latency) ? fmt(now.latency, 0) + " ms" : "queue grows forever"} tone={isFinite(now.latency) && now.latency < 300 ? "ok" : "bad"} />
          </div>
          <p className="muted small">A simplified model: bigger batches amortise the fixed cost and raise capacity, but each request waits for the batch to fill. At low traffic keep batches small; near capacity, batching is the only way to avoid an exploding queue.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Diode I-V curve and load line ================= */
const DIODES: Record<string, { Is: number; n: number }> = {
  "silicon diode": { Is: 1e-12, n: 1.05 },
  "Schottky diode": { Is: 1e-8, n: 1 },
  "red LED": { Is: 1e-18, n: 2 },
  "blue LED": { Is: 1e-26, n: 2 },
};
export function DiodeLoadLine() {
  const [kind, setKind] = useState("red LED");
  const [vs, setVs] = useState(3.3);
  const [r, setR] = useState(100);
  const [temp, setTemp] = useState(25);
  const { Is: Is0, n } = DIODES[kind];
  const Vt = (8.617e-5 * (temp + 273.15));
  const Is = Is0 * 2 ** ((temp - 25) / 5);
  const cur = (v: number) => Is * (Math.exp(Math.min(v / (n * Vt), 80)) - 1);
  let lo = 0,
    hi = vs;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if ((vs - mid) / r > cur(mid)) lo = mid;
    else hi = mid;
  }
  const vd = (lo + hi) / 2,
    id = (vs - vd) / r;
  const iMax = vs / r;
  const curve = linspace(0, Math.min(vs, 3.6), 120).map((v) => [v, Math.min(cur(v) * 1000, iMax * 1000 * 1.4)] as [number, number]);
  return (
    <LabFrame title="Where does a diode settle? Its curve meets the resistor's load line">
      <div className="labgrid">
        <div className="controls">
          <Select label="Device" value={kind} options={Object.keys(DIODES)} onChange={setKind} />
          <Slider label="Supply" value={vs} min={1} max={5} step={0.1} unit=" V" onChange={setVs} />
          <Slider label="Series resistor" value={r} min={10} max={1000} step={10} unit=" Ω" onChange={setR} />
          <Slider label="Temperature" value={temp} min={-20} max={100} step={5} unit=" °C" onChange={setTemp} />
        </div>
        <div>
          <LineChart
            height={220}
            xLabel="voltage across the diode (V)"
            yLabel="current (mA)"
            series={[
              { name: "diode I-V", pts: curve, color: "var(--c-loss)" },
              { name: "load line", pts: [[0, iMax * 1000], [vs, 0]], color: "var(--c-data)" },
              { name: "operating point", pts: [[vd, id * 1000]], color: "var(--c-model)", dots: true, width: 0 },
            ]}
          />
          <div className="stats">
            <Stat label="Forward voltage" value={fmt(vd, 2) + " V"} />
            <Stat label="Current" value={fmt(id * 1000, 1) + " mA"} tone={id * 1000 > 20 && kind.includes("LED") ? "bad" : "ok"} />
            <Stat label="Heat in resistor" value={fmt(id * id * r * 1000, 1) + " mW"} />
          </div>
          <p className="muted small">The diode only conducts once its voltage nears a material-dependent knee (about 0.3 V Schottky, 0.65 V silicon, 1.8 V red, 3 V blue), after which current rises steeply. Because the voltage barely moves, the resistor sets the current: I ≈ (Vs − Vf) / R. Heat shifts the knee down by about 2 mV per °C.</p>
        </div>
      </div>
    </LabFrame>
  );
}
