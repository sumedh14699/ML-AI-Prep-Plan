import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean, sigmoid, clamp } from "../../lib/rng";
import { LineChart } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= Logistic regression: fit a sigmoid by hand ================= */
export function LogOddsLab() {
  const pts = useMemo(() => {
    const r = rng(3);
    return range(30).map((i) => ({ x: (i < 15 ? -1.2 : 1.2) + gauss(r) * 1.1, y: i < 15 ? 0 : 1 }));
  }, []);
  const [w, setW] = useState(0.3);
  const [b, setB] = useState(0.8);
  const loss = (ww: number, bb: number) => mean(pts.map((p) => { const q = clamp(sigmoid(ww * p.x + bb), 1e-9, 1 - 1e-9); return -(p.y * Math.log(q) + (1 - p.y) * Math.log(1 - q)); }));
  const best = useMemo(() => {
    let ww = 0, bb = 0;
    for (let i = 0; i < 3000; i++) {
      let gw = 0, gb = 0;
      pts.forEach((p) => { const e = sigmoid(ww * p.x + bb) - p.y; gw += e * p.x; gb += e; });
      ww -= (0.3 * gw) / pts.length;
      bb -= (0.3 * gb) / pts.length;
    }
    return { w: ww, b: bb };
  }, [pts]);
  const acc = mean(pts.map((p) => ((sigmoid(w * p.x + b) > 0.5 ? 1 : 0) === p.y ? 1 : 0)));
  const L = loss(w, b), Lb = loss(best.w, best.b);
  return (
    <LabFrame title="Fit a sigmoid by hand: weight, bias and log-loss" actions={<button className="btn small" onClick={() => { setW(best.w); setB(best.b); }}>Snap to best fit</button>}>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Weight w (steepness)" value={w} min={-4} max={4} step={0.05} onChange={setW} />
          <Slider label="Bias b (shift)" value={b} min={-4} max={4} step={0.05} onChange={setB} />
        </div>
        <div>
          <LineChart
            height={220}
            xLabel="feature x"
            yLabel="P(class 1)"
            yDomain={[-0.05, 1.05]}
            series={[
              { name: "your sigmoid", pts: linspace(-5, 5, 100).map((x) => [x, sigmoid(w * x + b)] as [number, number]), color: "var(--c-loss)" },
              { name: "class 0", pts: pts.filter((p) => !p.y).map((p) => [p.x, 0] as [number, number]), color: "#2f6fed", dots: true, width: 0 },
              { name: "class 1", pts: pts.filter((p) => p.y).map((p) => [p.x, 1] as [number, number]), color: "#2a9d8f", dots: true, width: 0 },
            ]}
            vLines={Math.abs(w) > 1e-6 ? [{ x: -b / w, label: "boundary" }] : []}
          />
          <div className="stats">
            <Stat label="Log-loss" value={fmt(L, 3)} tone={L < Lb * 1.05 ? "ok" : L > Lb * 1.5 ? "bad" : "warn"} />
            <Stat label="Best possible" value={fmt(Lb, 3)} />
            <Stat label="Accuracy at 0.5" value={fmt(acc * 100, 0) + "%"} />
          </div>
          <p className="muted small">The boundary sits where w·x + b = 0. Accuracy only cares which side a point lands on, but log-loss also punishes confident mistakes, so a steep sigmoid in the wrong place is penalised hard. Try making w huge with b wrong.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Naive Bayes spam filter ================= */
const WORDS: [string, number, number][] = [
  ["free", 0.5, 0.05],
  ["winner", 0.3, 0.01],
  ["urgent", 0.35, 0.04],
  ["meeting", 0.03, 0.3],
  ["invoice", 0.1, 0.12],
  ["lunch", 0.02, 0.2],
  ["hello", 0.2, 0.35],
];
export function NaiveBayesLab() {
  const [prior, setPrior] = useState(0.3);
  const [on, setOn] = useState<Record<string, boolean>>({ free: true, winner: true });
  const contrib = WORDS.filter(([w]) => on[w]).map(([w, ps, ph]) => ({ w, v: Math.log(ps / ph) }));
  const logit = Math.log(prior / (1 - prior)) + contrib.reduce((s, c) => s + c.v, 0);
  const p = sigmoid(logit);
  const scale = Math.max(2, ...contrib.map((c) => Math.abs(c.v)));
  return (
    <LabFrame title="Naive Bayes: every word votes with its own weight">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Share of mail that is spam (prior)" value={prior} min={0.01} max={0.99} step={0.01} onChange={setPrior} />
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            {WORDS.map(([w]) => (
              <button key={w} className={"btn small" + (on[w] ? " primary" : "")} onClick={() => setOn((o) => ({ ...o, [w]: !o[w] }))}>{w}</button>
            ))}
          </div>
        </div>
        <div>
          <div style={{ margin: "6px 0" }}>
            {contrib.length === 0 && <p className="muted">Click words above to put them in the email.</p>}
            {contrib.map((c) => (
              <div key={c.w} style={{ display: "flex", alignItems: "center", gap: 8, margin: "3px 0" }}>
                <span style={{ width: 70, fontFamily: "monospace" }}>{c.w}</span>
                <div style={{ flex: 1, position: "relative", height: 14, background: "var(--panel2, rgba(128,128,128,.12))", borderRadius: 4 }}>
                  <div style={{ position: "absolute", top: 0, bottom: 0, left: c.v >= 0 ? "50%" : `${50 - (Math.abs(c.v) / scale) * 50}%`, width: `${(Math.abs(c.v) / scale) * 50}%`, background: c.v >= 0 ? "#e76f51" : "#2a9d8f", borderRadius: 4 }} />
                </div>
                <span style={{ width: 54, textAlign: "right" }}>{c.v >= 0 ? "+" : ""}{fmt(c.v, 1)}</span>
              </div>
            ))}
          </div>
          <div className="stats">
            <Stat label="Total log-odds of spam" value={fmt(logit, 1)} />
            <Stat label="P(spam)" value={fmt(p * 100, 1) + "%"} tone={p > 0.9 ? "bad" : p < 0.2 ? "ok" : "warn"} />
            <Stat label="Verdict" value={p > 0.5 ? "Spam" : "Keep"} tone={p > 0.5 ? "bad" : "ok"} />
          </div>
          <p className="muted small">Each word adds log(P(word | spam) / P(word | ham)) to the prior log-odds. Words that are common in both barely move the result. It is called naive because it treats words as independent: "free" and "winner" together are counted twice as evidence, which makes it overconfident but still a strong baseline.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Activation functions and gradient flow ================= */
const ACTS: Record<string, [(z: number) => number, (z: number) => number]> = {
  sigmoid: [(z) => sigmoid(z), (z) => sigmoid(z) * (1 - sigmoid(z))],
  tanh: [(z) => Math.tanh(z), (z) => 1 - Math.tanh(z) ** 2],
  relu: [(z) => Math.max(0, z), (z) => (z > 0 ? 1 : 0)],
  "leaky relu": [(z) => (z > 0 ? z : 0.1 * z), (z) => (z > 0 ? 1 : 0.1)],
  gelu: [(z) => 0.5 * z * (1 + Math.tanh(0.79788456 * (z + 0.044715 * z ** 3))), (z) => { const h = 1e-4; const f = (u: number) => 0.5 * u * (1 + Math.tanh(0.79788456 * (u + 0.044715 * u ** 3))); return (f(z + h) - f(z - h)) / (2 * h); }],
};
export function ActivationGradLab() {
  const [name, setName] = useState("sigmoid");
  const [z, setZ] = useState(1.5);
  const [layers, setLayers] = useState(10);
  const [f, df] = ACTS[name];
  const g = df(z) ** layers;
  return (
    <LabFrame title="Activation functions: shape, slope and the gradient after many layers">
      <div className="labgrid">
        <div className="controls">
          <Select label="Activation" value={name} options={Object.keys(ACTS)} onChange={setName} />
          <Slider label="Pre-activation z" value={z} min={-6} max={6} step={0.1} onChange={setZ} />
          <Slider label="Layers it is repeated through" value={layers} min={1} max={50} step={1} onChange={setLayers} />
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="z"
            yDomain={[-1.2, 2]}
            series={[
              { name: "f(z)", pts: linspace(-6, 6, 120).map((u) => [u, f(u)] as [number, number]), color: "var(--c-model)" },
              { name: "slope f′(z)", pts: linspace(-6, 6, 120).map((u) => [u, df(u)] as [number, number]), color: "var(--c-loss)" },
            ]}
            vLines={[{ x: z, label: "z" }]}
          />
          <div className="stats">
            <Stat label="Slope at z" value={fmt(df(z), 3)} tone={df(z) < 0.05 ? "bad" : "ok"} />
            <Stat label={`Gradient after ${layers} layers`} value={g < 1e-3 && g > 0 ? g.toExponential(1) : fmt(g, 3)} tone={g < 1e-4 ? "bad" : "ok"} />
          </div>
          <p className="muted small">Backprop multiplies one slope per layer, so a slope below 1 shrinks the signal exponentially. Sigmoid's slope never exceeds 0.25, which is why deep sigmoid nets stall; ReLU's slope is exactly 1 for positive inputs but 0 for negative ones (dead units), which leaky ReLU softens.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= RL discounting ================= */
export function DiscountLab() {
  const [gamma, setGamma] = useState(0.9);
  const [delay, setDelay] = useState(10);
  const [small, setSmall] = useState(1);
  const [big, setBig] = useState(5);
  const later = big * gamma ** delay;
  const horizon = gamma < 1 ? 1 / (1 - gamma) : Infinity;
  const pick = later > small ? "wait for the big reward" : "grab the small reward now";
  return (
    <LabFrame title="Discount factor γ: how much does the future count?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Discount γ" value={gamma} min={0} max={0.999} step={0.001} digits={3} onChange={setGamma} />
          <Slider label="Big reward arrives after (steps)" value={delay} min={1} max={60} step={1} onChange={setDelay} />
          <Slider label="Small reward available now" value={small} min={0} max={10} step={0.5} onChange={setSmall} />
          <Slider label="Big reward size" value={big} min={1} max={20} step={0.5} onChange={setBig} />
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="steps into the future"
            yLabel="weight γᵗ"
            yDomain={[0, 1]}
            series={[
              { name: `γ = ${fmt(gamma, 3)}`, pts: range(61).map((t) => [t, gamma ** t] as [number, number]), color: "var(--c-loss)" },
              { name: "γ = 0.5", pts: range(61).map((t) => [t, 0.5 ** t] as [number, number]), color: "var(--muted)", dashed: true },
              { name: "γ = 0.99", pts: range(61).map((t) => [t, 0.99 ** t] as [number, number]), color: "var(--c-data)", dashed: true },
            ]}
            vLines={[{ x: delay, label: "big reward" }]}
          />
          <div className="stats">
            <Stat label="Big reward, discounted today" value={fmt(later, 2)} tone={later > small ? "ok" : "warn"} />
            <Stat label="Effective horizon" value={isFinite(horizon) ? fmt(horizon, 0) + " steps" : "∞"} />
            <Stat label="The agent will" value={pick} tone={later > small ? "ok" : "bad"} />
          </div>
          <p className="muted small">A reward k steps away is worth γᵏ of its face value. With γ near 0 the agent is short-sighted and takes any immediate reward; near 1 it plans far ahead but learning gets slower and noisier. The horizon rule of thumb is 1 / (1 − γ).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= RC charging and cutoff ================= */
export function RCTimeLab() {
  const [rk, setRk] = useState(10);
  const [cu, setCu] = useState(10);
  const [v, setV] = useState(3.3);
  const tau = rk * 1e3 * cu * 1e-6; // seconds
  const fc = 1 / (2 * Math.PI * tau);
  const pts = linspace(0, 5 * tau, 100).map((t) => [t * 1000, v * (1 - Math.exp(-t / tau))] as [number, number]);
  return (
    <LabFrame title="RC circuit: time constant, charging and cutoff frequency">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Resistance" value={rk} min={0.1} max={1000} step={0.1} unit=" kΩ" log onChange={setRk} />
          <Slider label="Capacitance" value={cu} min={0.01} max={1000} step={0.01} unit=" µF" log onChange={setCu} />
          <Slider label="Step voltage" value={v} min={1} max={12} step={0.1} unit=" V" onChange={setV} />
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="time (ms)"
            yLabel="capacitor volts"
            series={[{ name: "V across C", pts, color: "var(--c-loss)" }]}
            hLines={[{ y: v * 0.632, label: "63% at τ", color: "var(--muted)" }, { y: v * 0.993, label: "99% at 5τ", color: "var(--muted)" }]}
            vLines={[{ x: tau * 1000, label: "τ" }]}
          />
          <div className="stats">
            <Stat label="Time constant τ = R·C" value={tau < 1 ? fmt(tau * 1000, 2) + " ms" : fmt(tau, 2) + " s"} />
            <Stat label="Settled (5τ)" value={5 * tau < 1 ? fmt(5 * tau * 1000, 1) + " ms" : fmt(5 * tau, 1) + " s"} />
            <Stat label="Low-pass cutoff" value={fc >= 1000 ? fmt(fc / 1000, 2) + " kHz" : fmt(fc, 2) + " Hz"} />
          </div>
          <p className="muted small">The same τ explains three things: how long a button-debounce capacitor takes to settle, how slowly a smoothed PWM output follows its duty cycle, and where a sensor filter starts cutting noise (f = 1 / 2πRC). Bigger R or C means slower and smoother.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Downsampling telemetry ================= */
export function DownsampleLab() {
  const [bucket, setBucket] = useState(60);
  const [method, setMethod] = useState("average");
  const data = useMemo(() => {
    const r = rng(4);
    const x = range(1440).map((t) => 22 + 4 * Math.sin((2 * Math.PI * t) / 1440) + gauss(r) * 0.3);
    [(300), 780, 1100].forEach((c, k) => range(4).forEach((j) => (x[c + j] += 9 - k * 2)));
    return x;
  }, []);
  const out: [number, number][] = [];
  for (let s = 0; s < data.length; s += bucket) {
    const g = data.slice(s, s + bucket);
    const mid = s + g.length / 2;
    if (method === "average") out.push([mid, mean(g)]);
    else if (method === "last") out.push([mid, g[g.length - 1]]);
    else {
      out.push([s + g.length * 0.25, Math.min(...g)]);
      out.push([s + g.length * 0.75, Math.max(...g)]);
    }
  }
  const trueMax = Math.max(...data);
  const keptMax = Math.max(...out.map((p) => p[1]));
  return (
    <LabFrame title="Downsample a day of telemetry without losing the spike">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Bucket size" value={bucket} min={1} max={240} step={1} unit=" min" onChange={setBucket} />
          <Select label="Keep per bucket" value={method} options={["average", "last", "min and max"]} onChange={setMethod} />
        </div>
        <div>
          <LineChart
            height={210}
            xLabel="minute of day"
            yLabel="°C"
            series={[
              { name: "raw (1440 points)", pts: data.map((v, t) => [t, v] as [number, number]), color: "var(--muted)" },
              { name: "stored", pts: out, color: "var(--c-loss)", dots: bucket > 20 },
            ]}
          />
          <div className="stats">
            <Stat label="Points stored" value={out.length} />
            <Stat label="Compression" value={fmt(data.length / out.length, 0) + "×"} />
            <Stat label="Highest value kept" value={fmt(keptMax, 1) + " °C"} tone={keptMax > trueMax - 1 ? "ok" : "bad"} />
            <Stat label="True peak" value={fmt(trueMax, 1) + " °C"} />
          </div>
          <p className="muted small">Averaging buckets shrinks storage but erases short spikes (three brief heat events here). Keeping min and max per bucket costs twice the points of an average yet preserves every extreme, which is what alerting and post-mortems need.</p>
        </div>
      </div>
    </LabFrame>
  );
}
