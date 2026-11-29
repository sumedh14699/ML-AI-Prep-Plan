import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, mean, std } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= Feature scaling and distance ================= */
export function FeatureScaleLab() {
  const [scaled, setScaled] = useState(false);
  const sdAge = 12,
    sdInc = 20000;
  const query = { age: 35, inc: 60000 };
  const cands = [
    { n: "A: same age, +$15,000 income", age: 35, inc: 75000 },
    { n: "B: 8 years older, +$500 income", age: 43, inc: 60500 },
    { n: "C: 3 years older, +$4,000 income", age: 38, inc: 64000 },
  ];
  const dist = (c: (typeof cands)[number]) => {
    const da = (c.age - query.age) / (scaled ? sdAge : 1),
      di = (c.inc - query.inc) / (scaled ? sdInc : 1);
    return { total: Math.hypot(da, di), da: Math.abs(da), di: Math.abs(di) };
  };
  const ds = cands.map(dist);
  const nearest = ds.reduce((b, d, i) => (d.total < ds[b].total ? i : b), 0);
  return (
    <LabFrame title="Who is the nearest neighbour? It depends on the units" actions={<button className="btn small" onClick={() => setScaled((s) => !s)}>{scaled ? "Standardized: click for raw" : "Raw units: click to standardize"}</button>}>
      <p className="muted small" style={{ marginTop: 0 }}>Query person: age {query.age}, income ${query.inc.toLocaleString()}. Which candidate is most similar?</p>
      {cands.map((c, i) => (
        <div key={c.n} style={{ margin: "8px 0", padding: 8, borderRadius: 8, border: i === nearest ? "2px solid #2a9d8f" : "1px solid var(--border, #ccc)" }}>
          <b>{c.n}</b> {i === nearest && <span style={{ color: "#2a9d8f" }}>← nearest</span>}
          <div style={{ display: "flex", height: 12, marginTop: 4, borderRadius: 4, overflow: "hidden", background: "var(--panel2, rgba(128,128,128,.12))" }}>
            <div style={{ width: `${(ds[i].da / (ds[i].da + ds[i].di || 1)) * 100}%`, background: "#2f6fed" }} />
            <div style={{ flex: 1, background: "#e9c46a" }} />
          </div>
          <small>distance {fmt(ds[i].total, scaled ? 2 : 0)} · age part {fmt((ds[i].da / (ds[i].da + ds[i].di || 1)) * 100, 0)}% (blue), income part {fmt((ds[i].di / (ds[i].da + ds[i].di || 1)) * 100, 0)}% (yellow)</small>
        </div>
      ))}
      <p className="muted small">In raw units one dollar counts as much as one year, so income swamps age and the nearest neighbour is simply whoever has the closest income. After standardizing (subtract the mean, divide by the spread) both features count equally. Always scale before kNN, SVMs, k-means and regularized models.</p>
    </LabFrame>
  );
}

/* ================= PCA explained variance ================= */
export function ExplainedVarianceLab() {
  const [decay, setDecay] = useState(1.2);
  const [noiseFloor, setNoise] = useState(0.02);
  const [k, setK] = useState(3);
  const d = 20;
  const ev = range(d).map((i) => (i + 1) ** -decay + noiseFloor);
  const tot = ev.reduce((a, b) => a + b, 0);
  const cum = ev.map((_, i) => ev.slice(0, i + 1).reduce((a, b) => a + b, 0) / tot);
  const k95 = cum.findIndex((c) => c >= 0.95) + 1;
  return (
    <LabFrame title="How many principal components do you need?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="How correlated the features are" value={decay} min={0.2} max={3} step={0.1} onChange={setDecay} />
          <Slider label="Noise in every direction" value={noiseFloor} min={0} max={0.2} step={0.005} digits={3} onChange={setNoise} />
          <Slider label="Components kept (k)" value={k} min={1} max={d} step={1} onChange={setK} />
        </div>
        <div>
          <LineChart height={210} xLabel="components" yLabel="share of variance" yDomain={[0, 1]} series={[{ name: "cumulative", pts: cum.map((c, i) => [i + 1, c] as [number, number]), color: "var(--c-loss)", dots: true }, { name: "each component", pts: ev.map((v, i) => [i + 1, v / tot] as [number, number]), color: "var(--c-model)" }]} hLines={[{ y: 0.95, label: "95%", color: "var(--muted)" }]} vLines={[{ x: k, label: "k" }]} />
          <div className="stats">
            <Stat label={`Variance kept with ${k}`} value={fmt(cum[k - 1] * 100, 1) + "%"} tone={cum[k - 1] >= 0.95 ? "ok" : "warn"} />
            <Stat label="Components for 95%" value={k95 > 0 ? k95 : "all 20"} />
            <Stat label="Compression" value={fmt(d / k, 1) + "× fewer numbers"} />
          </div>
          <p className="muted small">When features are strongly correlated, a few components hold almost all the variance and you can drop the rest safely. When they are nearly independent (low correlation) or the noise floor is high, the curve is almost a straight line and PCA cannot compress without losing information.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Training compute cost (6·N·D) ================= */
const GPUS: Record<string, { tf: number; usd: number }> = {
  "RTX 4090 (≈165 TFLOPs bf16)": { tf: 165, usd: 0.5 },
  "A100 (312 TFLOPs)": { tf: 312, usd: 1.5 },
  "H100 (≈990 TFLOPs)": { tf: 990, usd: 3 },
};
const human = (days: number) => (days < 1 ? fmt(days * 24, 1) + " hours" : days < 365 ? fmt(days, 1) + " days" : fmt(days / 365, 1) + " years");
export function ComputeCostLab() {
  const [logN, setLogN] = useState(9);
  const [logD, setLogD] = useState(11);
  const [gpu, setGpu] = useState("A100 (312 TFLOPs)");
  const [count, setCount] = useState(8);
  const [util, setUtil] = useState(0.4);
  const N = 10 ** logN,
    D = 10 ** logD;
  const g = GPUS[gpu];
  const stage = (tokens: number, mult = 6) => {
    const flops = mult * N * tokens;
    const sec = flops / (count * g.tf * 1e12 * util);
    return { flops, days: sec / 86400, cost: (sec / 3600) * count * g.usd };
  };
  const pre = stage(D);
  const sft = stage(2e9);
  const money = (v: number) => (v >= 1e6 ? "$" + fmt(v / 1e6, 1) + " M" : "$" + fmt(v, 0));
  return (
    <LabFrame title="What does a training run cost? FLOPs ≈ 6 × parameters × tokens">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Parameters (log10)" value={logN} min={7} max={12} step={0.1} onChange={setLogN} />
          <Slider label="Training tokens (log10)" value={logD} min={8} max={13.5} step={0.1} onChange={setLogD} />
          <Select label="GPU" value={gpu} options={Object.keys(GPUS)} onChange={setGpu} />
          <Slider label="Number of GPUs" value={count} min={1} max={4096} step={1} onChange={setCount} />
          <Slider label="Utilization of peak FLOPs" value={util} min={0.1} max={0.6} step={0.05} onChange={setUtil} />
        </div>
        <div>
          <div className="stats">
            <Stat label="Model" value={fmt(N / 1e9, 2) + " B params"} />
            <Stat label="Tokens per parameter" value={fmt(D / N, 0)} tone={D / N > 15 && D / N < 200 ? "ok" : "warn"} />
          </div>
          <table className="datatable" style={{ width: "100%", marginTop: 8 }}>
            <thead><tr><th align="left">stage</th><th>compute</th><th>wall time</th><th>rented cost</th></tr></thead>
            <tbody>
              <tr><td>Pre-training ({fmt(D / 1e9, 0)} B tokens)</td><td align="center">{(pre.flops).toExponential(1)} FLOPs</td><td align="center">{human(pre.days)}</td><td align="center">{money(pre.cost)}</td></tr>
              <tr><td>Instruction fine-tune (2 B tokens)</td><td align="center">{(sft.flops).toExponential(1)} FLOPs</td><td align="center">{human(sft.days)}</td><td align="center">{money(sft.cost)}</td></tr>
            </tbody>
          </table>
          <p className="muted small">Pre-training dominates by about 50 to 1000×, which is why most teams start from an open base model and only fine-tune. Roughly 20 tokens per parameter is the compute-optimal rule; small models are trained on far more (100 to 2000) because they are cheaper to serve afterwards. Real runs add failures, restarts and evaluation, so treat these as lower bounds.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Eval set size and confidence ================= */
const wilson = (p: number, n: number) => {
  const z = 1.96, den = 1 + (z * z) / n, c = p + (z * z) / (2 * n);
  const h = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return [Math.max(0, (c - h) / den), Math.min(1, (c + h) / den)] as [number, number];
};
export function EvalSampleSizeLab() {
  const [pa, setPa] = useState(0.8);
  const [pb, setPb] = useState(0.85);
  const [n, setN] = useState(100);
  const [la, ua] = wilson(pa, n),
    [lb, ub] = wilson(pb, n);
  const overlap = Math.max(la, lb) < Math.min(ua, ub);
  const delta = Math.abs(pb - pa);
  const need = delta > 0 ? Math.ceil(((1.96 + 0.84) ** 2 * (pa * (1 - pa) + pb * (1 - pb))) / delta ** 2) : Infinity;
  const ns = [20, 50, 100, 200, 500, 1000, 2000, 5000];
  return (
    <LabFrame title="Is system B really better than A? Test-set size decides">
      <div className="labgrid">
        <div className="controls">
          <Slider label="True accuracy of A" value={pa} min={0.5} max={0.99} step={0.01} onChange={setPa} />
          <Slider label="True accuracy of B" value={pb} min={0.5} max={0.99} step={0.01} onChange={setPb} />
          <Slider label="Test questions" value={n} min={20} max={5000} step={10} log onChange={setN} />
        </div>
        <div>
          <LineChart
            height={190}
            xLabel="test questions"
            yLabel="accuracy (95% interval)"
            yDomain={[0.4, 1]}
            series={[
              { name: "A upper", pts: ns.map((m) => [m, wilson(pa, m)[1]] as [number, number]), color: "var(--c-model)", dashed: true },
              { name: "A lower", pts: ns.map((m) => [m, wilson(pa, m)[0]] as [number, number]), color: "var(--c-model)", dashed: true },
              { name: "B upper", pts: ns.map((m) => [m, wilson(pb, m)[1]] as [number, number]), color: "var(--c-loss)", dashed: true },
              { name: "B lower", pts: ns.map((m) => [m, wilson(pb, m)[0]] as [number, number]), color: "var(--c-loss)", dashed: true },
            ]}
            vLines={[{ x: n, label: "now" }]}
          />
          <div className="stats">
            <Stat label="A measured range" value={`${fmt(la * 100, 0)}–${fmt(ua * 100, 0)}%`} />
            <Stat label="B measured range" value={`${fmt(lb * 100, 0)}–${fmt(ub * 100, 0)}%`} />
            <Stat label="Can you tell them apart?" value={overlap ? "No, ranges overlap" : "Yes"} tone={overlap ? "bad" : "ok"} />
            <Stat label="Questions needed (80% power)" value={isFinite(need) ? need.toLocaleString() : "∞"} />
          </div>
          <p className="muted small">A 5-point gap needs hundreds of independent test questions to show reliably, and a 1-point gap needs thousands. A leaderboard difference measured on 100 questions is usually noise. (The "needed" figure is the usual two-proportion approximation; paired tests on the same questions can need fewer.)</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= GNN message passing and over-smoothing ================= */
const EDGES: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2], [5, 6], [6, 7], [7, 8], [8, 9], [9, 5], [5, 7], [4, 5]];
export function MessagePassingLab() {
  const [rounds, setRounds] = useState(0);
  const init = useMemo(() => { const r = rng(5); return range(10).map((i) => (i < 5 ? 1 : -1) + gauss(r) * 0.3); }, []);
  const adj = useMemo(() => { const a: number[][] = range(10).map(() => []); EDGES.forEach(([u, v]) => { a[u].push(v); a[v].push(u); }); return a; }, []);
  const hist = useMemo(() => {
    const h = [init];
    for (let r = 0; r < 25; r++) { const x = h[h.length - 1]; h.push(x.map((v, i) => (v + adj[i].reduce((s, j) => s + x[j], 0)) / (1 + adj[i].length))); }
    return h;
  }, [init, adj]);
  const x = hist[rounds];
  const pos = range(10).map((i) => { const c = i < 5 ? 70 : 230; const a = ((i % 5) / 5) * 2 * Math.PI - Math.PI / 2; return [c + 45 * Math.cos(a), 90 + 45 * Math.sin(a)]; });
  const col = (v: number) => (v >= 0 ? `rgba(42,157,143,${Math.min(1, 0.25 + Math.abs(v) * 0.6)})` : `rgba(231,111,81,${Math.min(1, 0.25 + Math.abs(v) * 0.6)})`);
  const gap = (h: number[]) => Math.abs(mean(h.slice(0, 5)) - mean(h.slice(5)));
  return (
    <LabFrame title="Message passing: each node averages its neighbours (and eventually everything blurs)">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Message-passing rounds (layers)" value={rounds} min={0} max={25} step={1} onChange={setRounds} />
        </div>
        <div>
          <svg viewBox="0 0 300 180" style={{ width: "100%", maxWidth: 420 }}>
            {EDGES.map(([u, v], i) => <line key={i} x1={pos[u][0]} y1={pos[u][1]} x2={pos[v][0]} y2={pos[v][1]} stroke="currentColor" strokeOpacity={0.3} />)}
            {pos.map(([cx, cy], i) => (
              <g key={i}>
                <circle cx={cx} cy={cy} r={14} fill={col(x[i])} stroke="currentColor" strokeOpacity={0.5} />
                <text x={cx} y={cy + 4} fontSize={10} textAnchor="middle" fill="currentColor">{fmt(x[i], 1)}</text>
              </g>
            ))}
          </svg>
          <LineChart height={130} xLabel="rounds" yLabel="difference between the two groups" series={[{ name: "gap", pts: hist.map((h, r) => [r, gap(h)] as [number, number]), color: "var(--c-loss)" }]} vLines={[{ x: rounds, label: "now" }]} />
          <div className="stats">
            <Stat label="Group gap now" value={fmt(gap(x), 2)} tone={gap(x) > 0.6 ? "ok" : gap(x) < 0.15 ? "bad" : "warn"} />
            <Stat label="Spread inside group 1" value={fmt(std(x.slice(0, 5)), 2)} />
          </div>
          <p className="muted small">After one or two rounds, nodes in the same cluster agree and noise averages away, which is useful. After many rounds the single bridge between the groups lets everything mix and all nodes converge to the same value, so the model can no longer tell them apart. That is over-smoothing, and why most GNNs have only 2 to 4 layers.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Target leakage ================= */
export function LeakageLab() {
  const [signal, setSignal] = useState(0.8);
  const [leak, setLeak] = useState(0);
  const res = useMemo(() => {
    const r = rng(14);
    const make = (n: number) => range(n).map(() => { const y = r() < 0.5 ? 1 : 0; return { y, x: (y ? signal / 2 : -signal / 2) + gauss(r), xl: (y ? 1 : -1) * leak + gauss(r) * 0.5 }; });
    const val = make(4000);
    const score = (p: { x: number; xl: number }, useLeak: boolean) => p.x + (useLeak ? 3 * p.xl : 0);
    const acc = (data: typeof val, useLeak: boolean) => mean(data.map((p) => ((score(p, useLeak) > 0 ? 1 : 0) === p.y ? 1 : 0)));
    const prod = val.map((p) => ({ ...p, xl: gauss(r) * 0.5 }));
    return { valAcc: acc(val, true), prodAcc: acc(prod, true), honest: acc(val, false) };
  }, [signal, leak]);
  return (
    <LabFrame title="Target leakage: a validation score that collapses in production">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Real signal in honest features" value={signal} min={0} max={3} step={0.1} onChange={setSignal} />
          <Slider label="Leaky feature (e.g. 'refund issued' for a churn model)" value={leak} min={0} max={1.5} step={0.05} onChange={setLeak} />
        </div>
        <div>
          <Bars items={[
            { label: "validation accuracy (leak included)", value: res.valAcc * 100, color: "var(--c-data)" },
            { label: "accuracy after deployment (leak missing)", value: res.prodAcc * 100, color: "var(--c-loss)" },
            { label: "honest model, no leaky feature", value: res.honest * 100, color: "var(--c-model)" },
          ]} unit="%" digits={0} max={100} />
          <div className="stats">
            <Stat label="Drop at deployment" value={fmt((res.valAcc - res.prodAcc) * 100, 0) + " pts"} tone={res.valAcc - res.prodAcc > 5 ? "bad" : "ok"} />
          </div>
          <p className="muted small">A leaky feature is one that carries the answer but would not exist yet at prediction time (a field filled in after the outcome, a duplicate of the label, future data). It makes validation look great and the deployed model weak. Warning sign: one feature that is suspiciously predictive; test by removing it and checking that the score drops to something believable.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Robust z-scores ================= */
export function RobustZLab() {
  const [pct, setPct] = useState(10);
  const [size, setSize] = useState(8);
  const data = useMemo(() => {
    const r = rng(17);
    const base = range(200).map(() => 10 + gauss(r));
    const k = Math.round((pct / 100) * 200);
    const x = base.map((v, i) => (i < k ? 10 + size + gauss(r) * 0.5 : v));
    return x.map((v, i) => ({ v, out: i < k })).sort(() => 0);
  }, [pct, size]);
  const vals = data.map((d) => d.v);
  const mu = mean(vals),
    sd = std(vals);
  const med = [...vals].sort((a, b) => a - b)[Math.floor(vals.length / 2)];
  const mad = [...vals.map((v) => Math.abs(v - med))].sort((a, b) => a - b)[Math.floor(vals.length / 2)] || 1e-6;
  const zFlag = data.map((d) => Math.abs((d.v - mu) / sd) > 3);
  const rFlag = data.map((d) => Math.abs((0.6745 * (d.v - med)) / mad) > 3.5);
  const score = (f: boolean[]) => ({ hit: f.filter((b, i) => b && data[i].out).length, fa: f.filter((b, i) => b && !data[i].out).length });
  const a = score(zFlag),
    b = score(rFlag);
  const total = data.filter((d) => d.out).length;
  return (
    <LabFrame title="Outliers hide themselves: mean/std z-score vs median/MAD">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Share of readings that are faults" value={pct} min={0} max={40} step={1} unit="%" onChange={setPct} />
          <Slider label="How far the faults are from normal" value={size} min={2} max={15} step={0.5} onChange={setSize} />
        </div>
        <div>
          <LineChart
            height={190}
            xLabel="reading"
            series={[{ name: "data", pts: data.map((d, i) => [i, d.v] as [number, number]), color: "var(--muted)", dots: true, width: 0 }]}
            hLines={[{ y: mu + 3 * sd, label: "classic limit", color: "var(--c-loss)" }, { y: med + (3.5 * mad) / 0.6745, label: "robust limit", color: "var(--c-data)" }]}
          />
          <div className="stats">
            <Stat label="Faults caught: classic z" value={`${a.hit} / ${total}`} tone={a.hit >= total ? "ok" : "bad"} />
            <Stat label="Faults caught: robust" value={`${b.hit} / ${total}`} tone={b.hit >= total ? "ok" : "bad"} />
            <Stat label="False alarms (classic / robust)" value={`${a.fa} / ${b.fa}`} />
          </div>
          <p className="muted small">The mean and standard deviation are themselves dragged by the outliers, so the "3σ" limit stretches until the faults fall inside it (masking). The median and MAD shrug off a modest share of bad readings, so the robust limit stays put (push the share towards 40% and even it breaks down). Use them for sensor data, where faults are common.</p>
        </div>
      </div>
    </LabFrame>
  );
}
