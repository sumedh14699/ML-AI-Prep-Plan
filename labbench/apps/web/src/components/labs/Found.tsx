import { useMemo, useState } from "react";
import { rng, gauss, fmt, linspace, range, mean, std } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Stat } from "../ui/Controls";

/* ================= Matrices as transformations ================= */
const MAT_PRESETS: Record<string, number[]> = {
  identity: [1, 0, 0, 1],
  "scale ×2": [2, 0, 0, 2],
  "rotate 45°": [0.707, -0.707, 0.707, 0.707],
  shear: [1, 1, 0, 1],
  "reflect (y-axis)": [-1, 0, 0, 1],
  "project onto x": [1, 0, 0, 0],
  "stretch x": [2.5, 0, 0, 0.5],
};
export function VectorLab() {
  const [m, setM] = useState([1, 0.5, 0, 1]);
  const [v, setV] = useState([1, 1]);
  const [a, b, c, d] = m;
  const T = (x: number, y: number) => [a * x + b * y, c * x + d * y];
  const det = a * d - b * c;
  const tr = a + d;
  const disc = tr * tr - 4 * det;
  const eig = disc >= 0 ? [(tr + Math.sqrt(disc)) / 2, (tr - Math.sqrt(disc)) / 2] : null;
  const evec = (l: number) => (Math.abs(b) > 1e-9 ? [b, l - a] : Math.abs(c) > 1e-9 ? [l - d, c] : l === a ? [1, 0] : [0, 1]);
  const S = 3.2;
  const P = (x: number, y: number) => `${x},${-y}`;
  const Av = T(v[0], v[1]);
  return (
    <LabFrame title="A matrix is a way to move space">
      <div className="labgrid">
        <svg viewBox={`${-S} ${-S} ${2 * S} ${2 * S}`} className="embsvg" aria-label="Transformed grid">
          {range(9).map((i) => {
            const k = i - 4;
            const l1 = [T(k, -4), T(k, 4)],
              l2 = [T(-4, k), T(4, k)];
            return (
              <g key={i}>
                <line x1={k} y1={-4} x2={k} y2={4} stroke="var(--line)" strokeWidth={0.02} />
                <line y1={k} x1={-4} y2={k} x2={4} stroke="var(--line)" strokeWidth={0.02} />
                <line x1={l1[0][0]} y1={-l1[0][1]} x2={l1[1][0]} y2={-l1[1][1]} stroke="var(--accent)" strokeWidth={0.03} opacity={0.6} />
                <line x1={l2[0][0]} y1={-l2[0][1]} x2={l2[1][0]} y2={-l2[1][1]} stroke="var(--accent)" strokeWidth={0.03} opacity={0.6} />
              </g>
            );
          })}
          <polygon points={[P(0, 0), P(...(T(1, 0) as [number, number])), P(...(T(1, 1) as [number, number])), P(...(T(0, 1) as [number, number]))].join(" ")} fill="rgba(155,93,229,.25)" />
          {eig?.map((l, i) => {
            const e = evec(l);
            const n = Math.hypot(e[0], e[1]) || 1;
            return <line key={i} x1={(-3 * e[0]) / n} y1={(3 * e[1]) / n} x2={(3 * e[0]) / n} y2={(-3 * e[1]) / n} stroke="#c9a227" strokeWidth={0.04} strokeDasharray="0.15 0.1" />;
          })}
          <line x1={0} y1={0} x2={v[0]} y2={-v[1]} stroke="var(--c-data)" strokeWidth={0.07} />
          <line x1={0} y1={0} x2={Av[0]} y2={-Av[1]} stroke="var(--c-model)" strokeWidth={0.07} />
          <text x={v[0] + 0.1} y={-v[1]} fontSize={0.25} fill="var(--c-data)">
            v
          </text>
          <text x={Av[0] + 0.1} y={-Av[1]} fontSize={0.25} fill="var(--c-model)">
            Av
          </text>
        </svg>
        <div className="controls">
          <div className="row">
            {Object.keys(MAT_PRESETS).map((k) => (
              <button key={k} onClick={() => setM(MAT_PRESETS[k])}>
                {k}
              </button>
            ))}
          </div>
          <div className="matgrid">
            {m.map((x, i) => (
              <Slider key={i} label={["a", "b", "c", "d"][i]} value={x} min={-3} max={3} step={0.05} onChange={(nv) => setM(m.map((y, j) => (j === i ? nv : y)))} />
            ))}
          </div>
          <Slider label="v.x" value={v[0]} min={-3} max={3} step={0.05} onChange={(x) => setV([x, v[1]])} />
          <Slider label="v.y" value={v[1]} min={-3} max={3} step={0.05} onChange={(y) => setV([v[0], y])} />
          <p className="small">
            A = [[{fmt(a)}, {fmt(b)}], [{fmt(c)}, {fmt(d)}]] · v = ({fmt(v[0])}, {fmt(v[1])}) → Av = ({fmt(Av[0])}, {fmt(Av[1])})
          </p>
          <div className="stats">
            <Stat label="Determinant (area scale)" value={fmt(det, 3)} tone={Math.abs(det) < 1e-6 ? "warn" : undefined} />
            <Stat label="Eigenvalues" value={eig ? eig.map((x) => fmt(x)).join(", ") : "complex (rotation)"} />
          </div>
          <p className="muted small">The purple square is where the unit square goes; its area is |det|. det = 0 squashes space flat (information lost, no inverse). Yellow dashed lines are eigenvector directions: vectors there only get stretched, not turned. Every neural-network layer starts with exactly this: a matrix moving space.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Probability distributions + CLT ================= */
type Dist = "normal" | "uniform" | "exponential" | "binomial" | "poisson";
export function ProbabilityLab() {
  const [dist, setDist] = useState<Dist>("normal");
  const [p1, setP1] = useState(0);
  const [p2, setP2] = useState(1);
  const [n, setN] = useState(500);
  const [tab, setTab] = useState<"distributions" | "central limit theorem">("distributions");
  const [k, setK] = useState(5);
  const sampler = (r: () => number): (() => number) => {
    switch (dist) {
      case "normal":
        return () => p1 + p2 * gauss(r);
      case "uniform":
        return () => p1 + r() * Math.max(0.1, p2) * 2;
      case "exponential":
        return () => -Math.log(1 - r()) / Math.max(0.1, p2);
      case "binomial":
        return () => range(Math.round(Math.max(1, p1 + 10))).filter(() => r() < Math.min(1, Math.max(0, p2 / 3))).length;
      case "poisson":
        return () => {
          const L = Math.exp(-Math.max(0.1, p2 * 3));
          let kk = 0,
            pp = 1;
          do {
            kk++;
            pp *= r();
          } while (pp > L);
          return kk - 1;
        };
    }
  };
  const samples = useMemo(() => {
    const r = rng(3);
    const s = sampler(r);
    return range(n).map(s);
  }, [dist, p1, p2, n]);
  const means = useMemo(() => {
    const r = rng(4);
    const s = sampler(r);
    return range(1000).map(() => mean(range(k).map(s)));
  }, [dist, p1, p2, k]);
  const histo = (xs: number[], bins = 30) => {
    const lo = Math.min(...xs),
      hi = Math.max(...xs) + 1e-9;
    const h = new Array(bins).fill(0);
    xs.forEach((x) => h[Math.floor(((x - lo) / (hi - lo)) * bins)]++);
    return h.map((c, i) => [lo + ((hi - lo) * (i + 0.5)) / bins, c / xs.length] as [number, number]);
  };
  const labels: Record<Dist, [string, string]> = {
    normal: ["mean μ", "std σ"],
    uniform: ["start", "half width"],
    exponential: ["(unused)", "rate λ"],
    binomial: ["trials − 10", "success prob ×3"],
    poisson: ["(unused)", "rate ÷ 3"],
  };
  return (
    <LabFrame title="Probability: sampling from distributions">
      <Seg value={tab} options={["distributions", "central limit theorem"] as const} onChange={setTab} />
      <div className="labgrid">
        <div>
          {tab === "distributions" ? (
            <LineChart series={[{ name: "sample histogram", pts: histo(samples) }]} xLabel="value" yLabel="share of samples" height={230} />
          ) : (
            <LineChart series={[{ name: `means of ${k} samples`, pts: histo(means) }]} xLabel="sample mean" yLabel="share" height={230} />
          )}
        </div>
        <div className="controls">
          <Select label="Distribution" value={dist} options={["normal", "uniform", "exponential", "binomial", "poisson"] as Dist[]} onChange={setDist} />
          <Slider label={labels[dist][0]} value={p1} min={-3} max={10} step={0.1} onChange={setP1} />
          <Slider label={labels[dist][1]} value={p2} min={0.1} max={3} step={0.05} onChange={setP2} />
          {tab === "distributions" ? (
            <>
              <Slider label="Samples" value={n} min={10} max={5000} step={10} onChange={setN} />
              <div className="stats">
                <Stat label="Sample mean" value={fmt(mean(samples), 3)} />
                <Stat label="Sample std" value={fmt(std(samples), 3)} />
              </div>
              <p className="muted small">With few samples the histogram is jagged. With many it converges to the true shape (law of large numbers).</p>
            </>
          ) : (
            <>
              <Slider label="Samples averaged per mean (n)" value={k} min={1} max={100} step={1} onChange={setK} />
              <Stat label="Std of the means" value={fmt(std(means), 3)} />
              <p className="muted small">Pick the skewed exponential distribution. Averages of n samples look more and more like a bell curve, and their spread shrinks like 1/√n. This is why averaged losses and metrics behave so predictably.</p>
            </>
          )}
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= NumPy broadcasting ================= */
export function BroadcastViz() {
  const [a, setA] = useState("3,1");
  const [b, setB] = useState("1,4");
  const pa = a.split(",").map((s) => parseInt(s)).filter((x) => x > 0);
  const pb = b.split(",").map((s) => parseInt(s)).filter((x) => x > 0);
  const L = Math.max(pa.length, pb.length);
  const A = [...Array(L - pa.length).fill(null), ...pa];
  const B = [...Array(L - pb.length).fill(null), ...pb];
  const rows = range(L).map((i) => {
    const x = A[i],
      y = B[i];
    if (x === null) return { x: "–", y, out: y, why: "missing in A → treated as 1" };
    if (y === null) return { x, y: "–", out: x, why: "missing in B → treated as 1" };
    if (x === y) return { x, y, out: x, why: "equal" };
    if (x === 1) return { x, y, out: y, why: "A has 1 → stretched" };
    if (y === 1) return { x, y, out: x, why: "B has 1 → stretched" };
    return { x, y, out: NaN, why: "incompatible: neither is 1" };
  });
  const ok = rows.every((r) => !isNaN(r.out as number));
  const out2 = ok && L === 2 ? [rows[0].out as number, rows[1].out as number] : null;
  return (
    <LabFrame title="Broadcasting: how NumPy combines different shapes">
      <div className="row">
        <label className="select">
          <span>Shape of A</span>
          <input value={a} onChange={(e) => setA(e.target.value)} />
        </label>
        <label className="select">
          <span>Shape of B</span>
          <input value={b} onChange={(e) => setB(e.target.value)} />
        </label>
        {[
          ["3,1", "1,4"],
          ["5,3", "3"],
          ["4,3", "4"],
          ["2,3,4", "3,1"],
        ].map(([x, y]) => (
          <button key={x + y} onClick={() => { setA(x); setB(y); }}>
            ({x}) + ({y})
          </button>
        ))}
      </div>
      <table className="compare">
        <thead>
          <tr>
            <th>dim (right-aligned)</th>
            <th>A</th>
            <th>B</th>
            <th>result</th>
            <th>rule</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={isNaN(r.out as number) ? "bad" : ""}>
              <td>{i - L}</td>
              <td>{r.x}</td>
              <td>{r.y}</td>
              <td>{isNaN(r.out as number) ? "✕" : r.out}</td>
              <td>{r.why}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Result shape: <b>{ok ? `(${rows.map((r) => r.out).join(", ")})` : "ValueError: operands could not be broadcast together"}</b>
      </p>
      {out2 && out2[0] <= 8 && out2[1] <= 8 && (
        <div className="bcast" style={{ gridTemplateColumns: `repeat(${out2[1]}, 22px)` }}>
          {range(out2[0] * out2[1]).map((k) => {
            const i = Math.floor(k / out2[1]),
              j = k % out2[1];
            const aCopy = (A[0] === 1 && i > 0) || (A[1] === 1 && j > 0);
            const bCopy = (B[0] === 1 && i > 0) || (B[0] === null && i > 0) || (B[1] === 1 && j > 0);
            return <span key={k} className={(aCopy ? "ac " : "") + (bCopy ? "bc" : "")} title={`[${i},${j}]`} />;
          })}
        </div>
      )}
      <p className="muted small">Shapes are compared from the right. Two sizes fit if they are equal or one is 1 (which gets virtually copied, no memory used). Lighter cells above are copies. Most shape bugs in ML code come from accidental broadcasting, for example (n,) − (n,1) silently giving (n,n).</p>
    </LabFrame>
  );
}

/* ================= Descriptive statistics ================= */
export function StatsLab() {
  const [txt, setTxt] = useState("52, 55, 49, 61, 58, 50, 54, 57, 53, 56");
  const [r, setR] = useState(0.7);
  const xs = txt.split(/[\s,]+/).map(Number).filter((v) => !isNaN(v) && txt.trim() !== "");
  const sorted = [...xs].sort((a, b) => a - b);
  const med = sorted.length ? (sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2) : 0;
  const pts = useMemo(() => {
    const g = rng(2);
    return range(120).map(() => {
      const a = gauss(g),
        b = gauss(g);
      return [a, r * a + Math.sqrt(1 - r * r) * b] as [number, number];
    });
  }, [r]);
  return (
    <LabFrame title="Describing data: centre, spread, relationship">
      <label className="select">
        <span>Your numbers (edit freely)</span>
        <input value={txt} onChange={(e) => setTxt(e.target.value)} />
      </label>
      <div className="row">
        <button onClick={() => setTxt(txt + ", 300")}>Add an outlier (300)</button>
        <button onClick={() => setTxt("52, 55, 49, 61, 58, 50, 54, 57, 53, 56")}>Reset</button>
      </div>
      <LineChart series={[{ name: "values", pts: xs.map((x, i) => [x, (i % 5) * 0.2] as [number, number]), dots: true }]} vLines={[{ x: mean(xs), label: "mean" }, { x: med, label: "median" }]} yDomain={[-0.2, 1.2]} xLabel="value" height={140} />
      <div className="stats">
        <Stat label="Mean" value={fmt(mean(xs))} />
        <Stat label="Median" value={fmt(med)} />
        <Stat label="Std deviation" value={fmt(std(xs))} />
        <Stat label="Range" value={xs.length ? `${sorted[0]} – ${sorted[sorted.length - 1]}` : "–"} />
      </div>
      <p className="muted small">One outlier drags the mean and inflates the standard deviation; the median barely moves. Robust statistics matter for messy real data.</p>
      <div className="labgrid">
        <LineChart series={[{ name: "points", pts, dots: true }]} xLabel="x" yLabel="y" height={220} />
        <div className="controls">
          <Slider label="Correlation r" value={r} min={-0.99} max={0.99} step={0.01} onChange={setR} />
          <p className="small">r measures how well a straight line describes the relationship, from −1 to +1. r = 0 does not mean "unrelated": a perfect U-shape has r ≈ 0. And correlation never proves causation.</p>
        </div>
      </div>
    </LabFrame>
  );
}

export function HistogramBars({ values }: { values: number[] }) {
  return <Bars items={values.map((v, i) => ({ label: String(i), value: v }))} />;
}
