import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

const erf = (x: number) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; };
const cdf = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
const invCdf = (p: number) => { let lo = -6, hi = 6; for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (cdf(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; };

/* ================= Why a forest beats its trees (and when it doesn't) ================= */
export function ForestVoteLab() {
  const [p, setP] = useState(0.65);
  const [rho, setRho] = useState(0.2);
  const sizes = [1, 3, 5, 9, 15, 25, 41, 61, 101];
  const acc = useMemo(() => {
    const r = rng(9);
    const c = invCdf(p);
    const M = 1500;
    const wins = sizes.map(() => 0);
    for (let m = 0; m < M; m++) {
      const z = gauss(r);
      let correct = 0, t = 0;
      sizes.forEach((n, si) => {
        for (; t < n; t++) if (Math.sqrt(rho) * z + Math.sqrt(1 - rho) * gauss(r) < c) correct++;
        if (correct > n / 2) wins[si]++;
      });
    }
    return wins.map((w) => w / M);
  }, [p, rho]);
  return (
    <LabFrame title="A forest of weak trees: accuracy vs number of trees and their correlation">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Accuracy of one tree" value={p} min={0.51} max={0.9} step={0.01} onChange={setP} />
          <Slider label="Correlation between trees' mistakes" value={rho} min={0} max={0.95} step={0.05} onChange={setRho} />
        </div>
        <div>
          <LineChart height={210} xLabel="number of trees" yLabel="majority-vote accuracy" yDomain={[0.4, 1]} series={[{ name: "forest", pts: sizes.map((n, i) => [n, acc[i]] as [number, number]), color: "var(--c-loss)", dots: true }, { name: "single tree", pts: sizes.map((n) => [n, p] as [number, number]), color: "var(--muted)", dashed: true }]} />
          <div className="stats">
            <Stat label="One tree" value={fmt(p * 100, 0) + "%"} />
            <Stat label="Forest of 101" value={fmt(acc[acc.length - 1] * 100, 0) + "%"} tone={acc[acc.length - 1] > p + 0.1 ? "ok" : "warn"} />
            <Stat label="Gain" value={"+" + fmt((acc[acc.length - 1] - p) * 100, 0) + " pts"} />
          </div>
          <p className="muted small">With independent mistakes, voting drives accuracy towards 100%. When trees make the same mistakes (high correlation) the vote cannot fix them. That is why random forests randomise both the rows and the features each tree sees: to decorrelate the trees.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Exact Shapley waterfall ================= */
const FEATS = [
  { n: "floor area (m²)", mean: 100, min: 30, max: 250, step: 5, init: 160 },
  { n: "rooms", mean: 3, min: 1, max: 8, step: 1, init: 5 },
  { n: "age (years)", mean: 20, min: 0, max: 80, step: 1, init: 45 },
  { n: "distance to centre (km)", mean: 10, min: 1, max: 40, step: 1, init: 3 },
];
const model = (x: number[]) => 50 + 2.5 * x[0] + 12 * x[1] - 1.8 * x[2] - 6 * x[3] + 0.08 * x[0] * (x[1] - 3);
function shapley(x: number[], base: number[]) {
  const n = x.length;
  const perms: number[][] = [];
  const rec = (a: number[], rest: number[]) => { if (!rest.length) perms.push(a); else rest.forEach((r, i) => rec([...a, r], rest.filter((_, j) => j !== i))); };
  rec([], range(n));
  const phi = new Array(n).fill(0);
  perms.forEach((pm) => {
    const cur = [...base];
    let prev = model(cur);
    pm.forEach((f) => { cur[f] = x[f]; const v = model(cur); phi[f] += v - prev; prev = v; });
  });
  return phi.map((v) => v / perms.length);
}
export function ShapWaterfallLab() {
  const [x, setX] = useState(FEATS.map((f) => f.init));
  const base = FEATS.map((f) => f.mean);
  const phi = shapley(x, base);
  const b0 = model(base),
    pred = model(x);
  const span = Math.max(40, ...phi.map(Math.abs));
  return (
    <LabFrame title="Why this prediction? Each feature's exact Shapley contribution">
      <div className="labgrid">
        <div className="controls">
          {FEATS.map((f, i) => (
            <Slider key={f.n} label={f.n} value={x[i]} min={f.min} max={f.max} step={f.step} onChange={(v) => setX((p) => p.map((q, k) => (k === i ? v : q)))} />
          ))}
        </div>
        <div>
          <p className="muted small" style={{ margin: "0 0 6px" }}>Starting from the price of an average house ({fmt(b0, 0)}k):</p>
          {phi.map((v, i) => (
            <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, margin: "4px 0" }}>
              <span style={{ width: 170, fontSize: 13 }}>{FEATS[i].n}</span>
              <div style={{ flex: 1, position: "relative", height: 16, background: "var(--panel2, rgba(128,128,128,.12))", borderRadius: 4 }}>
                <div style={{ position: "absolute", top: 0, bottom: 0, left: v >= 0 ? "50%" : `${50 - (Math.abs(v) / span) * 50}%`, width: `${Math.min(50, (Math.abs(v) / span) * 50)}%`, background: v >= 0 ? "#2a9d8f" : "#e76f51", borderRadius: 4 }} />
              </div>
              <span style={{ width: 60, textAlign: "right" }}>{v >= 0 ? "+" : ""}{fmt(v, 0)}k</span>
            </div>
          ))}
          <div className="stats">
            <Stat label="Average house" value={fmt(b0, 0) + "k"} />
            <Stat label="This house" value={fmt(pred, 0) + "k"} tone="ok" />
            <Stat label="Contributions add up to" value={fmt(phi.reduce((a, b) => a + b, 0), 0) + "k = " + fmt(pred - b0, 0) + "k"} />
          </div>
          <p className="muted small">Shapley values average each feature's marginal effect over every order in which features could be revealed. They always sum to the gap between this prediction and the baseline, and the area × rooms interaction is shared fairly between the two features.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Frequency spectrum of a signal ================= */
export function SpectrumLab() {
  const [fs, setFs] = useState(1000);
  const [f1, setF1] = useState(50);
  const [f2, setF2] = useState(120);
  const [a2, setA2] = useState(0.5);
  const [noise, setNoise] = useState(0.3);
  const N = 256;
  const { sig, spec } = useMemo(() => {
    const r = rng(12);
    const sig = range(N).map((i) => Math.sin((2 * Math.PI * f1 * i) / fs) + a2 * Math.sin((2 * Math.PI * f2 * i) / fs) + noise * gauss(r));
    const spec = range(N / 2).map((k) => {
      let re = 0,
        im = 0;
      sig.forEach((v, i) => {
        const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1));
        re += v * w * Math.cos((2 * Math.PI * k * i) / N);
        im -= v * w * Math.sin((2 * Math.PI * k * i) / N);
      });
      return (2 * Math.sqrt(re * re + im * im)) / (N * 0.5);
    });
    return { sig, spec };
  }, [fs, f1, f2, a2, noise]);
  const peak = spec.slice(1).reduce((b, v, i) => (v > spec[b] ? i + 1 : b), 1);
  const nyq = fs / 2;
  return (
    <LabFrame title="Time domain vs frequency domain: what is hidden in a signal?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Sample rate" value={fs} min={200} max={2000} step={50} unit=" Hz" onChange={setFs} />
          <Slider label="Tone 1 frequency" value={f1} min={5} max={900} step={5} unit=" Hz" onChange={setF1} />
          <Slider label="Tone 2 frequency" value={f2} min={5} max={900} step={5} unit=" Hz" onChange={setF2} />
          <Slider label="Tone 2 strength" value={a2} min={0} max={1} step={0.05} onChange={setA2} />
          <Slider label="Noise" value={noise} min={0} max={2} step={0.05} onChange={setNoise} />
        </div>
        <div>
          <LineChart height={130} xLabel="sample" series={[{ name: "waveform", pts: sig.slice(0, 128).map((v, i) => [i, v] as [number, number]), color: "var(--muted)" }]} />
          <LineChart height={170} xLabel="frequency (Hz)" yLabel="strength" series={[{ name: "spectrum", pts: spec.map((v, k) => [(k * fs) / N, v] as [number, number]), color: "var(--c-loss)" }]} />
          <div className="stats">
            <Stat label="Strongest peak" value={fmt((peak * fs) / N, 0) + " Hz"} />
            <Stat label="Frequency resolution" value={fmt(fs / N, 1) + " Hz"} />
            <Stat label="Highest visible" value={fmt(nyq, 0) + " Hz"} tone={Math.max(f1, f2) < nyq ? "ok" : "bad"} />
          </div>
          <p className="muted small">The waveform looks like a mess, but the spectrum shows two clean peaks. A tone above half the sample rate folds back to a wrong, lower frequency (try tone 2 at 700 Hz with 1000 Hz sampling). Machine-health, audio and vibration features all start from this view.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Series and parallel resistor networks ================= */
export function SeriesParallelLab() {
  const [topo, setTopo] = useState("R1 in series with (R2 ∥ R3)");
  const [vs, setVs] = useState(5);
  const [R, setR] = useState([100, 220, 330]);
  const par = (a: number, b: number) => (a * b) / (a + b);
  const [r1, r2, r3] = R;
  let req = 0, i1 = 0, i2 = 0, i3 = 0;
  if (topo === "all in series") { req = r1 + r2 + r3; i1 = i2 = i3 = vs / req; }
  else if (topo === "all in parallel") { req = 1 / (1 / r1 + 1 / r2 + 1 / r3); i1 = vs / r1; i2 = vs / r2; i3 = vs / r3; }
  else if (topo === "(R1 + R2) ∥ R3") { req = par(r1 + r2, r3); i1 = i2 = vs / (r1 + r2); i3 = vs / r3; }
  else { req = r1 + par(r2, r3); const it = vs / req; const vp = it * par(r2, r3); i1 = it; i2 = vp / r2; i3 = vp / r3; }
  const total = (topo === "(R1 + R2) ∥ R3" ? i1 + i3 : topo === "all in parallel" ? i1 + i2 + i3 : i1);
  const pw = [i1 * i1 * r1, i2 * i2 * r2, i3 * i3 * r3];
  return (
    <LabFrame title="Series and parallel: equivalent resistance, current and heat">
      <div className="labgrid">
        <div className="controls">
          <Select label="Wiring" value={topo} options={["R1 in series with (R2 ∥ R3)", "(R1 + R2) ∥ R3", "all in series", "all in parallel"]} onChange={setTopo} />
          <Slider label="Supply" value={vs} min={1} max={12} step={0.5} unit=" V" onChange={setVs} />
          {R.map((v, i) => (
            <Slider key={i} label={`R${i + 1}`} value={v} min={10} max={1000} step={10} unit=" Ω" onChange={(x) => setR((p) => p.map((q, k) => (k === i ? x : q)))} />
          ))}
        </div>
        <div>
          <div className="stats">
            <Stat label="Equivalent resistance" value={fmt(req, 0) + " Ω"} />
            <Stat label="Current from the supply" value={fmt(total * 1000, 1) + " mA"} />
            <Stat label="Total power" value={fmt(vs * total * 1000, 1) + " mW"} />
          </div>
          <Bars items={pw.map((p, i) => ({ label: `heat in R${i + 1} (mW)`, value: p * 1000, color: ["#2a9d8f", "#2f6fed", "#e9c46a"][i] }))} digits={1} />
          <p className="muted small">Series adds resistances and shares one current; parallel adds conductances and shares one voltage, so the equivalent resistance is always smaller than the smallest branch. Power is I²R, so the biggest resistor in a series chain gets hottest, and the smallest in a parallel bank.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Decision-tree split: impurity ================= */
export function GiniSplitLab() {
  const [crit, setCrit] = useState("gini");
  const [sep, setSep] = useState(1.2);
  const [thr, setThr] = useState(0);
  const data = useMemo(() => {
    const r = rng(8);
    return range(60).map((i) => ({ x: (i % 2 ? sep : -sep) + gauss(r), y: i % 2 }));
  }, [sep]);
  const imp = (ys: number[]) => {
    if (!ys.length) return 0;
    const p = mean(ys);
    return crit === "gini" ? 2 * p * (1 - p) : p <= 0 || p >= 1 ? 0 : -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
  };
  const score = (t: number) => {
    const L = data.filter((d) => d.x <= t).map((d) => d.y),
      R = data.filter((d) => d.x > t).map((d) => d.y);
    return { L, R, w: (L.length * imp(L) + R.length * imp(R)) / data.length };
  };
  const ts = linspace(-4, 4, 80);
  const curve = ts.map((t) => [t, score(t).w] as [number, number]);
  const best = curve.reduce((a, b) => (b[1] < a[1] ? b : a));
  const cur = score(thr);
  const parent = imp(data.map((d) => d.y));
  return (
    <LabFrame title="Where should a tree cut? Impurity before and after a split">
      <div className="labgrid">
        <div className="controls">
          <Select label="Impurity measure" value={crit} options={["gini", "entropy"]} onChange={setCrit} />
          <Slider label="Class separation" value={sep} min={0.2} max={2.5} step={0.1} onChange={setSep} />
          <Slider label="Split threshold" value={thr} min={-4} max={4} step={0.1} onChange={setThr} />
        </div>
        <div>
          <LineChart
            height={210}
            xLabel="threshold on the feature"
            yLabel="weighted impurity after split"
            series={[
              { name: "impurity", pts: curve, color: "var(--c-loss)" },
              { name: "class 0", pts: data.filter((d) => !d.y).map((d) => [d.x, 0.02] as [number, number]), color: "#2f6fed", dots: true, width: 0 },
              { name: "class 1", pts: data.filter((d) => d.y).map((d) => [d.x, 0.04] as [number, number]), color: "#2a9d8f", dots: true, width: 0 },
            ]}
            vLines={[{ x: thr, label: "yours" }, { x: best[0], label: "best", color: "var(--c-data)" }]}
          />
          <div className="stats">
            <Stat label="Left / right samples" value={`${cur.L.length} / ${cur.R.length}`} />
            <Stat label="Impurity before" value={fmt(parent, 3)} />
            <Stat label="After your split" value={fmt(cur.w, 3)} />
            <Stat label="Information gain" value={fmt(parent - cur.w, 3)} tone={parent - cur.w > (parent - best[1]) * 0.9 ? "ok" : "warn"} />
          </div>
          <p className="muted small">A tree tries every threshold and keeps the one that makes the two sides purest (largest drop in impurity). Gini and entropy almost always agree. With heavily overlapping classes even the best cut removes little impurity, which is why deep trees overfit by chasing tiny gains.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Grid vs random search ================= */
const objective = (lr: number, wd: number) => 0.55 + 0.4 * Math.exp(-(((Math.log10(lr) + 2.5) / 0.45) ** 2)) + 0.05 * Math.exp(-(((Math.log10(wd) + 3) / 2) ** 2));
export function RandomSearchLab() {
  const [seed, setSeed] = useState(1);
  const [trials, setTrials] = useState(9);
  const side = Math.round(Math.sqrt(trials));
  const grid = useMemo(() => {
    const out: [number, number][] = [];
    for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) out.push([-5 + (4 * (i + 0.5)) / side + 0, -6 + (5 * (j + 0.5)) / side]);
    return out;
  }, [side]);
  const rand = useMemo(() => {
    const r = rng(seed * 31);
    return range(side * side).map(() => [-5 + 4 * r(), -6 + 5 * r()] as [number, number]);
  }, [seed, side]);
  const best = (pts: [number, number][]) => Math.max(...pts.map(([a, b]) => objective(10 ** a, 10 ** b)));
  const X = (a: number) => ((a + 5) / 4) * 200,
    Y = (b: number) => 200 - ((b + 6) / 5) * 200;
  const cells = range(40).flatMap((i) => range(40).map((j) => ({ i, j, v: objective(10 ** (-5 + (4 * (i + 0.5)) / 40), 10 ** (-6 + (5 * (j + 0.5)) / 40)) })));
  const panel = (pts: [number, number][], title: string) => (
    <div>
      <b>{title}</b>
      <svg viewBox="0 0 210 210" style={{ width: "100%", maxWidth: 240 }}>
        {cells.map((c) => <rect key={c.i + "-" + c.j} x={c.i * 5} y={200 - (c.j + 1) * 5} width={5} height={5} fill={`rgba(42,157,143,${((c.v - 0.55) / 0.45).toFixed(2)})`} />)}
        {pts.map(([a, b], k) => <circle key={k} cx={X(a)} cy={Y(b)} r={4} fill="#e76f51" stroke="#fff" />)}
        <text x={2} y={208} fontSize={9} fill="currentColor">learning rate (log) →</text>
      </svg>
      <div className="stats"><Stat label="Best score found" value={fmt(best(pts), 3)} tone={best(pts) > 0.93 ? "ok" : "warn"} /></div>
    </div>
  );
  return (
    <LabFrame title="Grid search vs random search with the same budget" actions={<button className="btn small" onClick={() => setSeed((s) => s + 1)}>New random draw</button>}>
      <div className="controls">
        <Slider label="Trials (squared grid)" value={trials} min={4} max={36} step={1} onChange={setTrials} />
      </div>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
        {panel(grid, `Grid (${side}×${side})`)}
        {panel(rand, `Random (${side * side})`)}
      </div>
      <p className="muted small">The dark band is the good learning rate; weight decay barely matters. A grid tests only {side} distinct learning rates and repeats each one for every weight-decay value, wasting trials. Random search tests {side * side} distinct learning rates, so it usually lands closer to the band. Press "New random draw" to see how lucky it gets.</p>
    </LabFrame>
  );
}
