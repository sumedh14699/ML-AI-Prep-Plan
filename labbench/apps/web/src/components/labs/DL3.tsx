import { useMemo, useRef, useState } from "react";
import { makeData, split, accuracy } from "../../lib/datasets";
import { MLP, type Act } from "../../lib/nn";
import { rng, gauss, fmt, linspace, range, softmax, sigmoid, mean } from "../../lib/rng";
import { PlotCanvas } from "../ui/PlotCanvas";
import { LineChart, Bars, Heatmap } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat } from "../ui/Controls";
import { useProgress } from "../../store";

/* ================= Quantization ================= */
export function QuantizationLab() {
  const [bits, setBits] = useState(8);
  const [outliers, setOutliers] = useState(false);
  const [scheme, setScheme] = useState<"per-tensor" | "per-channel">("per-tensor");
  const [sym, setSym] = useState(true);
  const W = useMemo(() => {
    const r = rng(2);
    const ch = [0.02, 0.2].map((s) => range(256).map(() => gauss(r) * s));
    if (outliers) ch[1][3] = 2.5;
    return ch;
  }, [outliers]);
  const quant = (xs: number[], lo: number, hi: number) => {
    const levels = 2 ** bits - 1;
    if (sym) {
      const m = Math.max(Math.abs(lo), Math.abs(hi));
      const scale = m / (2 ** (bits - 1) - 1);
      return { q: xs.map((x) => Math.round(x / scale) * scale), scale };
    }
    const scale = (hi - lo) / levels;
    const zp = Math.round(-lo / scale);
    return { q: xs.map((x) => (Math.round(x / scale) + zp - zp) * scale), scale };
  };
  const all = W.flat();
  const res =
    scheme === "per-tensor"
      ? (() => {
          const { q, scale } = quant(all, Math.min(...all), Math.max(...all));
          return { q: [q.slice(0, 256), q.slice(256)], scales: [scale, scale] };
        })()
      : (() => {
          const a = W.map((c) => quant(c, Math.min(...c), Math.max(...c)));
          return { q: a.map((x) => x.q), scales: a.map((x) => x.scale) };
        })();
  const err = W.map((c, k) => mean(c.map((v, i) => (v - res.q[k][i]) ** 2)) / mean(c.map((v) => v * v)));
  const uniq = W.map((_, k) => new Set(res.q[k].map((v) => v.toFixed(8))).size);
  const hist = (xs: number[], lo: number, hi: number) => {
    const n = 60;
    const h = new Array(n).fill(0);
    xs.forEach((x) => h[Math.min(n - 1, Math.max(0, Math.floor(((x - lo) / (hi - lo)) * n)))]++);
    return h.map((c, i) => [lo + ((hi - lo) * (i + 0.5)) / n, c] as [number, number]);
  };
  return (
    <LabFrame title="Quantization: fewer bits per weight">
      <div className="labgrid">
        <div>
          {W.map((c, k) => (
            <div key={k}>
              <small className="muted">
                Channel {k + 1} (weights spread ±{k ? "0.2" : "0.02"}{k && outliers ? " plus one outlier" : ""})
              </small>
              <LineChart
                series={[
                  { name: "original", pts: hist(c, -0.6, 0.6), color: "var(--c-data)" },
                  { name: "quantized", pts: hist(res.q[k], -0.6, 0.6), color: "var(--c-model)" },
                ]}
                height={120}
                xLabel="weight value"
              />
            </div>
          ))}
        </div>
        <div className="controls">
          <Slider label="Bits" value={bits} min={2} max={8} step={1} onChange={setBits} />
          <Seg value={scheme} options={["per-tensor", "per-channel"] as const} onChange={setScheme} />
          <Toggle label="Symmetric (zero maps exactly to 0)" value={sym} onChange={setSym} />
          <Toggle label="Add one large outlier weight" value={outliers} onChange={setOutliers} />
          <div className="stats">
            <Stat label="Size vs fp32" value={((bits / 32) * 100).toFixed(1) + "%"} />
            <Stat label="Ch1 relative error" value={(err[0] * 100).toFixed(2) + "%"} tone={err[0] > 0.05 ? "bad" : undefined} />
            <Stat label="Ch2 relative error" value={(err[1] * 100).toFixed(2) + "%"} />
            <Stat label="Distinct values used (ch1)" value={uniq[0]} />
          </div>
          <p className="small">q = round(w / scale) · scale. One scale for the whole tensor is set by the largest value, so the small-valued channel collapses onto a handful of levels. Per-channel scales fix that. Outliers are the main enemy of low-bit quantization (that is what methods like GPTQ, AWQ and LLM.int8 work around).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Preference learning (RLHF / DPO) ================= */
const PAIRS = [
  { p: "How do I reset my router?", a: "Unplug it for 30 seconds, plug it back in, and wait two minutes for the lights to settle.", b: "Great question!!! Routers are fascinating devices with a long history. There are many ways to think about resetting, and it depends on many factors, so let me explain everything in detail before we begin." },
  { p: "What is 17 × 3?", a: "51.", b: "Sorry, I am not able to help with maths." },
  { p: "Summarise: the meeting moved to Friday 3pm.", a: "The meeting is now on Friday at 3pm.", b: "The meeting, which had been scheduled, has now been moved, and it will take place on Friday, specifically at 3pm in the afternoon, as decided." },
  { p: "Is it safe to mix bleach and ammonia?", a: "No. It releases toxic chloramine gas. Never mix them.", b: "Sure! Mixing cleaners makes them extra strong!" },
  { p: "Name a prime number above 10.", a: "13 is prime.", b: "Here are some thoughts on numbers in general, which are very important in many fields!" },
  { p: "Translate 'thank you' to Spanish.", a: "Gracias.", b: "Sorry, I can only respond in English." },
];
const pfeat = (t: string) => [t.split(/\s+/).length / 20, /sorry|not able|only/i.test(t) ? 1 : 0, /\d/.test(t) ? 1 : 0, (t.match(/!/g) ?? []).length / 2];
const PF = ["length", "refuses", "has a number", "exclamations"];
export function PreferenceLab() {
  const [picks, setPicks] = useState<Record<number, "a" | "b">>({});
  const [rA, setRA] = useState(1);
  const [rB, setRB] = useState(0);
  const w = useMemo(() => {
    let w = [0, 0, 0, 0];
    const data = Object.entries(picks).map(([i, c]) => {
      const pr = PAIRS[+i];
      const [win, lose] = c === "a" ? [pr.a, pr.b] : [pr.b, pr.a];
      return pfeat(win).map((v, k) => v - pfeat(lose)[k]);
    });
    for (let it = 0; it < 400; it++) {
      const g = [0, 0, 0, 0];
      for (const d of data) {
        const p = sigmoid(d.reduce((s, v, k) => s + v * w[k], 0));
        d.forEach((v, k) => (g[k] += (1 - p) * v));
      }
      w = w.map((wk, k) => wk + 0.3 * g[k] - 0.01 * wk);
    }
    return w;
  }, [picks]);
  const reward = (t: string) => pfeat(t).reduce((s, v, k) => s + v * w[k], 0);
  return (
    <LabFrame title="Learning from human preferences">
      <p className="small">
        <b>Bradley–Terry model:</b> P(A preferred over B) = σ(r_A − r_B). With r_A = {rA.toFixed(1)}, r_B = {rB.toFixed(1)}: <b>{(sigmoid(rA - rB) * 100).toFixed(1)}%</b>
      </p>
      <div className="row">
        <Slider label="reward A" value={rA} min={-3} max={3} step={0.1} onChange={setRA} />
        <Slider label="reward B" value={rB} min={-3} max={3} step={0.1} onChange={setRB} />
      </div>
      <h5>Be the labeller: pick the better answer</h5>
      <div className="pairs">
        {PAIRS.map((pr, i) => (
          <div key={i} className="pair">
            <b>{pr.p}</b>
            {(["a", "b"] as const).map((k) => (
              <button key={k} className={"opt " + (picks[i] === k ? "right" : "")} onClick={() => setPicks({ ...picks, [i]: k })}>
                {pr[k]}
                <small className="muted"> · reward model score {fmt(reward(pr[k]), 2)}</small>
              </button>
            ))}
          </div>
        ))}
      </div>
      <h5>What the reward model learned from your {Object.keys(picks).length} labels</h5>
      <Bars items={PF.map((f, k) => ({ label: f, value: w[k], color: w[k] >= 0 ? "var(--c-model)" : "var(--accent)" }))} />
      <p className="muted small">A reward model only sees simple features here. If labellers happen to like long answers, it learns "longer = better", and a policy optimised against it will start padding answers (reward hacking). Try picking the long answers on purpose and watch the length weight grow.</p>
    </LabFrame>
  );
}

/* ================= Saliency on a tiny image classifier ================= */
export function SaliencyLab() {
  const N = 7;
  const make = (vert: boolean, r: () => number) =>
    range(N * N).map((k) => {
      const i = Math.floor(k / N),
        j = k % N;
      const pos = 1 + Math.floor(r() * 5);
      const on = vert ? j === pos : i === pos;
      return (on ? 1 : 0) + (r() < 0.08 ? 1 : 0) > 0 ? 1 : 0;
    });
  const model = useMemo(() => {
    const r = rng(3);
    const data = range(300).map((i) => ({ x: make(i % 2 === 0, r), y: i % 2 === 0 ? 1 : 0 }));
    let w = new Array(N * N).fill(0),
      b = 0;
    for (let it = 0; it < 200; it++) {
      const g = new Array(N * N).fill(0);
      let gb = 0;
      for (const d of data) {
        const p = sigmoid(d.x.reduce((s, v, k) => s + v * w[k], b));
        d.x.forEach((v, k) => (g[k] += (p - d.y) * v));
        gb += p - d.y;
      }
      w = w.map((wk, k) => wk - (0.5 * g[k]) / data.length - 0.001 * wk);
      b -= (0.5 * gb) / data.length;
    }
    return { w, b };
  }, []);
  const [img, setImg] = useState<number[]>(() => make(true, rng(99)));
  const p = sigmoid(img.reduce((s, v, k) => s + v * model.w[k], model.b));
  const toGrid = (a: number[]) => range(N).map((i) => a.slice(i * N, i * N + N));
  return (
    <LabFrame title="Interpretability: what pixels drive the decision?">
      <div className="convwrap">
        <div>
          <small className="muted">Input (click to draw)</small>
          <div className="pxgrid" style={{ gridTemplateColumns: `repeat(${N}, 1fr)` }}>
            {img.map((v, k) => (
              <span key={k} className="px big" style={{ background: v ? "var(--fg)" : undefined }} onClick={() => setImg(img.map((x, q) => (q === k ? 1 - x : x)))} />
            ))}
          </div>
          <div className="row">
            <button onClick={() => setImg(make(true, rng(Date.now() % 1000)))}>random vertical</button>
            <button onClick={() => setImg(make(false, rng(Date.now() % 1000)))}>random horizontal</button>
          </div>
        </div>
        <div>
          <small className="muted">Learned weights (orange = says "vertical")</small>
          <Heatmap data={toGrid(model.w)} diverging showValues={false} />
        </div>
        <div>
          <small className="muted">Attribution = input × weight</small>
          <Heatmap data={toGrid(img.map((v, k) => v * model.w[k]))} diverging showValues={false} />
        </div>
      </div>
      <Stat label="P(vertical line)" value={(p * 100).toFixed(1) + "%"} />
      <p className="muted small">For a linear model, input × weight is the exact contribution of each pixel. For deep nets, methods like gradient × input, integrated gradients and SHAP approximate the same idea. Attribution maps can look convincing and still be misleading, so check them by deleting the "important" pixels and seeing whether the prediction really changes.</p>
    </LabFrame>
  );
}

/* ================= Data augmentation ================= */
export function AugmentationLab() {
  const N = 16;
  const base = (i: number, j: number) => (i === 8 && j >= 2 && j <= 12) || (Math.abs(i - 8) === 13 - j && j >= 9 && j <= 13) ? 1 : 0; // arrow pointing right
  const [rot, setRot] = useState(15);
  const [flip, setFlip] = useState(false);
  const [shift, setShift] = useState(2);
  const [noise, setNoise] = useState(0.05);
  const [bright, setBright] = useState(0.2);
  const [seed, setSeed] = useState(1);
  const aug = (s: number) => {
    const r = rng(s);
    const a = ((r() * 2 - 1) * rot * Math.PI) / 180;
    const dx = Math.round((r() * 2 - 1) * shift),
      dy = Math.round((r() * 2 - 1) * shift);
    const f = flip && r() < 0.5;
    const br = 1 + (r() * 2 - 1) * bright;
    return range(N * N).map((k) => {
      let i = Math.floor(k / N) - dy,
        j = (k % N) - dx;
      if (f) j = N - 1 - j;
      const ci = i - 7.5,
        cj = j - 7.5;
      const si = Math.round(Math.cos(a) * ci - Math.sin(a) * cj + 7.5),
        sj = Math.round(Math.sin(a) * ci + Math.cos(a) * cj + 7.5);
      const v = si >= 0 && sj >= 0 && si < N && sj < N ? base(si, sj) : 0;
      return Math.min(1, Math.max(0, v * br + gauss(r) * noise));
    });
  };
  const samples = range(8).map((k) => aug(seed * 100 + k));
  return (
    <LabFrame title="Data augmentation: more data for free">
      <div className="labgrid">
        <div className="augs">
          {samples.map((s, k) => (
            <div key={k} className="pxgrid tiny" style={{ gridTemplateColumns: `repeat(${N}, 1fr)` }}>
              {s.map((v, q) => (
                <span key={q} style={{ background: `rgba(128,128,128,${v})` }} />
              ))}
            </div>
          ))}
          <p className="muted small">Label for all of these: "arrow pointing RIGHT".</p>
        </div>
        <div className="controls">
          <Slider label="Max rotation (°)" value={rot} min={0} max={180} step={1} onChange={setRot} />
          <Slider label="Max shift (pixels)" value={shift} min={0} max={5} step={1} onChange={setShift} />
          <Slider label="Pixel noise" value={noise} min={0} max={0.5} step={0.01} onChange={setNoise} />
          <Slider label="Brightness change" value={bright} min={0} max={0.8} step={0.05} onChange={setBright} />
          <Toggle label="Random horizontal flip" value={flip} onChange={setFlip} />
          <button onClick={() => setSeed((s) => s + 1)}>New batch</button>
          {(flip || rot > 90) && <p className="warnline">This augmentation breaks the label: a flipped or heavily rotated "right" arrow is now a "left" arrow. Augmentations must keep the label true.</p>}
          <p className="muted small">Good augmentations encode what should not change the answer (small shifts, lighting, noise). The right set depends on the task: flips are fine for cats, wrong for text or arrows.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Distillation ================= */
export function DistillationLab() {
  const classes = ["cat", "dog", "fox", "car", "truck"];
  const teacher = [5, 3.2, 2.6, -1, -1.5];
  const [T, setT] = useState(1);
  const [s, setS] = useState([2, 0, 0, 0, 0]);
  const pt = softmax(teacher, T),
    ps = softmax(s, T);
  const kl = pt.reduce((a, p, i) => a + p * Math.log(p / ps[i]), 0);
  const hardCE = -Math.log(softmax(s)[0]);
  return (
    <LabFrame title="Knowledge distillation: a small student learns from a big teacher">
      <div className="labgrid">
        <div>
          <h5>Teacher's soft targets at temperature {T.toFixed(1)}</h5>
          <Bars items={classes.map((c, i) => ({ label: c, value: pt[i] }))} max={1} digits={3} />
          <h5>Student's prediction</h5>
          <Bars items={classes.map((c, i) => ({ label: c, value: ps[i], color: "var(--c-model)" }))} max={1} digits={3} />
        </div>
        <div className="controls">
          <Slider label="Temperature T" value={T} min={0.5} max={10} step={0.1} onChange={setT} />
          {classes.map((c, i) => (
            <Slider key={c} label={`student logit: ${c}`} value={s[i]} min={-3} max={6} step={0.1} onChange={(v) => setS(s.map((x, j) => (j === i ? v : x)))} />
          ))}
          <div className="stats">
            <Stat label="KL(teacher ‖ student)" value={kl.toFixed(4)} />
            <Stat label="Hard-label loss (cat)" value={hardCE.toFixed(4)} />
          </div>
          <p className="muted small">At high temperature the teacher reveals "dark knowledge": this cat image looks a bit like a dog and a fox, and nothing like a truck. A hard label ("cat", 100%) hides that. Matching the soft targets teaches the student how classes relate, so it learns more from each example.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Pruning ================= */
export function PruningLab() {
  const data = useMemo(() => makeData("moons", 300, 0.12, 6), []);
  const { train, test } = useMemo(() => split(data, 0.3, 1), [data]);
  const trained = useMemo(() => {
    const m = new MLP([2, 16, 16, 1], "tanh", "sigmoid", 3);
    const X = train.map((p) => [p.x, p.y]),
      Y = train.map((p) => p.c);
    for (let e = 0; e < 400; e++) m.train(X, Y, 0.02, "adam");
    return m;
  }, [train]);
  const [sparsity, setSparsity] = useState(0.5);
  const [ft, setFt] = useState(0);
  const pruned = useMemo(() => {
    const m = new MLP([2, 16, 16, 1], "tanh", "sigmoid", 3);
    m.W = trained.W.map((M) => M.map((r) => [...r]));
    m.B = trained.B.map((r) => [...r]);
    const mags = m.W.flat(2).map(Math.abs).sort((a, b) => a - b);
    const thr = mags[Math.floor(sparsity * (mags.length - 1))] ?? 0;
    m.mask = m.W.map((M) => M.map((r) => r.map((w) => (sparsity > 0 && Math.abs(w) <= thr ? 0 : 1))));
    m.W = m.W.map((M, l) => M.map((r, j) => r.map((w, i) => w * m.mask![l][j][i])));
    const X = train.map((p) => [p.x, p.y]),
      Y = train.map((p) => p.c);
    for (let e = 0; e < ft; e++) m.train(X, Y, 0.01, "adam");
    return m;
  }, [trained, sparsity, ft]);
  const f0 = (x: number, y: number) => trained.predict([x, y]);
  const f1 = (x: number, y: number) => pruned.predict([x, y]);
  const kept = pruned.mask!.flat(2).filter((v) => v).length;
  return (
    <LabFrame title="Pruning: remove the weights that matter least">
      <div className="labgrid">
        <div>
          <PlotCanvas points={test} predict={f1} size={260} res={40} />
          <small className="muted">Hidden layer 1 → 2 weights (black = pruned)</small>
          <Heatmap data={pruned.W[1]} diverging showValues={false} />
        </div>
        <div className="controls">
          <Slider label="Sparsity (share of weights removed)" value={sparsity} min={0} max={0.99} step={0.01} onChange={(v) => { setSparsity(v); setFt(0); }} />
          <Slider label="Fine-tuning epochs after pruning" value={ft} min={0} max={200} step={10} onChange={setFt} />
          <div className="stats">
            <Stat label="Original test acc" value={(accuracy(test, f0) * 100).toFixed(1) + "%"} />
            <Stat label="Pruned test acc" value={(accuracy(test, f1) * 100).toFixed(1) + "%"} tone={accuracy(test, f1) < accuracy(test, f0) - 0.05 ? "bad" : "ok"} />
            <Stat label="Weights kept" value={`${kept} / ${pruned.W.flat(2).length}`} />
          </div>
          <p className="muted small">Magnitude pruning zeroes the smallest weights. Networks are usually over-parameterised, so a large share can go with little loss, especially after a little fine-tuning. Push it to 95% and the accuracy collapses.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Floating point formats ================= */
const FMTS = {
  fp32: { e: 8, m: 23 },
  fp16: { e: 5, m: 10 },
  bf16: { e: 8, m: 7 },
  "fp8 (e4m3)": { e: 4, m: 3 },
} as const;
function encode(x: number, e: number, m: number) {
  const bias = 2 ** (e - 1) - 1;
  const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
  let a = Math.abs(x);
  const maxExp = 2 ** e - 2 - bias;
  const maxVal = (2 - 2 ** -m) * 2 ** maxExp;
  if (a > maxVal * (1 + 2 ** -(m + 1))) return { sign, exp: 2 ** e - 1, mant: 0, val: sign ? -Infinity : Infinity, maxVal, minNormal: 2 ** (1 - bias) };
  let ex = a === 0 ? 1 - bias : Math.max(1 - bias, Math.floor(Math.log2(a)));
  let frac = a / 2 ** ex;
  let mant: number,
    expBits: number;
  if (ex === 1 - bias && frac < 1) {
    mant = Math.round(frac * 2 ** m);
    expBits = 0;
    if (mant === 2 ** m) {
      mant = 0;
      expBits = 1;
    }
  } else {
    mant = Math.round((frac - 1) * 2 ** m);
    if (mant === 2 ** m) {
      mant = 0;
      ex++;
    }
    expBits = ex + bias;
  }
  const val = (sign ? -1 : 1) * (expBits === 0 ? (mant / 2 ** m) * 2 ** (1 - bias) : (1 + mant / 2 ** m) * 2 ** (expBits - bias));
  return { sign, exp: expBits, mant, val: Math.min(val, maxVal), maxVal, minNormal: 2 ** (1 - bias) };
}
export function FloatFormatLab() {
  const [txt, setTxt] = useState("0.1");
  const x = parseFloat(txt) || 0;
  return (
    <LabFrame title="Number formats: what precision really means">
      <label className="select">
        <span>Value to store</span>
        <input value={txt} onChange={(e) => setTxt(e.target.value)} />
      </label>
      <div className="row">
        {["0.1", "3.14159265", "70000", "0.00001", "1e-8", "65504", "-2.5"].map((v) => (
          <button key={v} onClick={() => setTxt(v)}>
            {v}
          </button>
        ))}
      </div>
      <table className="compare">
        <thead>
          <tr>
            <th>format</th>
            <th>bits (sign | exponent | mantissa)</th>
            <th>stored value</th>
            <th>error</th>
            <th>max value</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(FMTS).map(([name, f]) => {
            const r = encode(x, f.e, f.m);
            const bin = (v: number, n: number) => v.toString(2).padStart(n, "0").slice(-n);
            const err = Math.abs(r.val - x) / (Math.abs(x) || 1);
            return (
              <tr key={name}>
                <td>
                  <b>{name}</b>
                </td>
                <td className="bits">
                  <span className="sb">{r.sign}</span>
                  <span className="eb">{bin(r.exp, f.e)}</span>
                  <span className="mb">{f.m > 12 ? bin(r.mant, f.m).slice(0, 12) + "…" : bin(r.mant, f.m)}</span>
                </td>
                <td>{isFinite(r.val) ? r.val.toPrecision(8) : "overflow → inf"}</td>
                <td className={err > 0.01 || !isFinite(r.val) ? "bad" : ""}>{isFinite(r.val) ? (err * 100).toExponential(1) + "%" : "–"}</td>
                <td>{r.maxVal.toExponential(2)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="muted small">Exponent bits set the range; mantissa bits set the precision. fp16 overflows above 65504, which is why fp16 training needs loss scaling. bf16 keeps fp32's range with less precision, so it rarely overflows; that is why most modern training uses bf16. int8/fp8 need careful scaling.</p>
    </LabFrame>
  );
}

/* ================= Debug training ================= */
const SCEN = {
  healthy: "Healthy run",
  "lr too high": "Learning rate far too high",
  "lr too low": "Learning rate far too low",
  "shuffled labels": "Labels shuffled (bug in data loading)",
  "unscaled inputs": "Inputs not normalized (×50)",
  "too small model": "Model too small for the pattern",
  "no regularization, tiny data": "Tiny dataset, big model, no regularization",
} as const;
type Scen = keyof typeof SCEN;
export function DebugTrainingLab() {
  const [scen, setScen] = useState<Scen>("healthy");
  const [mystery, setMystery] = useState<Scen | null>(null);
  const [guess, setGuess] = useState<Scen | "">("");
  const active = mystery ?? scen;
  const curves = useMemo(() => {
    const n = active === "no regularization, tiny data" ? 30 : 300;
    const data = makeData("circles", n + 150, 0.08, 2);
    const tr = data.slice(0, n),
      te = data.slice(n);
    const r = rng(5);
    const labels = active === "shuffled labels" ? tr.map(() => (r() < 0.5 ? 1 : 0)) : tr.map((p) => p.c);
    const sc = active === "unscaled inputs" ? 50 : 1;
    const sizes = active === "too small model" ? [2, 1, 1] : active === "no regularization, tiny data" ? [2, 32, 32, 1] : [2, 8, 8, 1];
    const lr = active === "lr too high" ? 2 : active === "lr too low" ? 0.00005 : 0.03;
    const m = new MLP(sizes, "tanh" as Act, "sigmoid", 4);
    const X = tr.map((p) => [p.x * sc, p.y * sc]);
    const loss = (pts: typeof tr, ys: number[]) => mean(pts.map((p, i) => {
      const a = Math.min(1 - 1e-7, Math.max(1e-7, m.predict([p.x * sc, p.y * sc])));
      return -(ys[i] * Math.log(a) + (1 - ys[i]) * Math.log(1 - a));
    }));
    const out: { e: number; tr: number; te: number }[] = [];
    for (let e = 0; e <= 300; e++) {
      if (e % 6 === 0) out.push({ e, tr: Math.min(3, loss(tr, labels)), te: Math.min(3, loss(te, te.map((p) => p.c))) });
      m.train(X, labels, lr, "adam");
    }
    return out;
  }, [active]);
  return (
    <LabFrame title="Debug a training run from its loss curves">
      <div className="row">
        <Select label="Scenario" value={scen} options={Object.entries(SCEN).map(([value, label]) => ({ value: value as Scen, label }))} onChange={(v) => { setScen(v); setMystery(null); }} />
        <button
          className="primary"
          onClick={() => {
            const keys = Object.keys(SCEN) as Scen[];
            setMystery(keys[Math.floor(Math.random() * keys.length)]);
            setGuess("");
          }}
        >
          🎲 Mystery run
        </button>
      </div>
      <LineChart series={[{ name: "train loss", pts: curves.map((c) => [c.e, c.tr]) }, { name: "validation loss", pts: curves.map((c) => [c.e, c.te]) }]} xLabel="epoch" yLabel="loss" yDomain={[0, 1.6]} height={230} hLines={[{ y: Math.log(2), label: "random guessing (0.69)" }]} />
      {mystery && (
        <div className="row">
          <Select label="What went wrong?" value={guess || ("" as Scen)} options={[{ value: "" as Scen, label: "choose…" }, ...Object.entries(SCEN).map(([value, label]) => ({ value: value as Scen, label }))]} onChange={setGuess} />
          {guess && <span className={guess === mystery ? "okline" : "warnline"}>{guess === mystery ? "Correct!" : `No: it was "${SCEN[mystery]}".`}</span>}
        </div>
      )}
      <ul className="small">
        <li>Train loss stuck at 0.69 on both sets: the model learns nothing (labels broken, lr too low, or model too small).</li>
        <li>Spiky, exploding or flat-at-high loss early: learning rate too high or inputs badly scaled.</li>
        <li>Train falls but validation rises: overfitting. Get more data, regularize, or stop early.</li>
      </ul>
    </LabFrame>
  );
}

/* ================= Ablation tracker ================= */
export function AblationLab() {
  const { ablations, addAblation, removeAblation } = useProgress();
  const [f, setF] = useState({ hypothesis: "", change: "", baseline: "", result: "", verdict: "unclear" as "supported" | "rejected" | "unclear" });
  const md = ["| hypothesis | change | baseline | result | verdict |", "|---|---|---|---|---|", ...ablations.map((a) => `| ${a.hypothesis} | ${a.change} | ${a.baseline} | ${a.result} | ${a.verdict} |`)].join("\n");
  return (
    <LabFrame title="Ablation and hypothesis log" tag="Research tool">
      <div className="formgrid">
        <label>
          Hypothesis<input value={f.hypothesis} onChange={(e) => setF({ ...f, hypothesis: e.target.value })} placeholder="Adding x² features will fix the circles dataset" />
        </label>
        <label>
          One change<input value={f.change} onChange={(e) => setF({ ...f, change: e.target.value })} placeholder="features: x,y → x,y,x²,y²" />
        </label>
        <label>
          Baseline metric<input value={f.baseline} onChange={(e) => setF({ ...f, baseline: e.target.value })} placeholder="test acc 52%" />
        </label>
        <label>
          Result metric<input value={f.result} onChange={(e) => setF({ ...f, result: e.target.value })} placeholder="test acc 97%" />
        </label>
        <label>
          Verdict
          <select value={f.verdict} onChange={(e) => setF({ ...f, verdict: e.target.value as typeof f.verdict })}>
            <option>supported</option>
            <option>rejected</option>
            <option>unclear</option>
          </select>
        </label>
        <button
          className="primary"
          disabled={!f.hypothesis || !f.change}
          onClick={() => {
            addAblation(f);
            setF({ hypothesis: "", change: "", baseline: "", result: "", verdict: "unclear" });
          }}
        >
          Save entry
        </button>
      </div>
      {ablations.length > 0 && (
        <>
          <table className="compare">
            <thead>
              <tr>
                <th>hypothesis</th>
                <th>change</th>
                <th>baseline</th>
                <th>result</th>
                <th>verdict</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {ablations.map((a) => (
                <tr key={a.id}>
                  <td>{a.hypothesis}</td>
                  <td>{a.change}</td>
                  <td>{a.baseline}</td>
                  <td>{a.result}</td>
                  <td className={a.verdict === "supported" ? "ok" : a.verdict === "rejected" ? "bad" : ""}>{a.verdict}</td>
                  <td>
                    <button onClick={() => removeAblation(a.id)} aria-label="Delete entry">
                      ✕
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <button onClick={() => navigator.clipboard?.writeText(md)}>Copy as Markdown table</button>
        </>
      )}
      <p className="muted small">Rule: change one thing at a time, keep the seed and data fixed, and write the hypothesis before you run. Entries are stored on this device.</p>
    </LabFrame>
  );
}

/* ================= Fairness ================= */
export function FairnessLab() {
  const [baseA, setBaseA] = useState(0.5);
  const [baseB, setBaseB] = useState(0.3);
  const [shiftB, setShiftB] = useState(0.5);
  const [tA, setTA] = useState(0);
  const [tB, setTB] = useState(0);
  const [linked, setLinked] = useState(true);
  const pop = (base: number, shift: number, seed: number) => {
    const r = rng(seed);
    return range(2000).map((i) => {
      const y = i < 2000 * base ? 1 : 0;
      return { y, s: (y ? 1 : -1) + gauss(r) * 1.1 - shift };
    });
  };
  const A = useMemo(() => pop(baseA, 0, 1), [baseA]);
  const B = useMemo(() => pop(baseB, shiftB, 2), [baseB, shiftB]);
  const m = (g: { y: number; s: number }[], t: number) => {
    const sel = g.filter((p) => p.s >= t);
    const tp = sel.filter((p) => p.y).length,
      pos = g.filter((p) => p.y).length,
      neg = g.length - pos;
    return { rate: sel.length / g.length, tpr: tp / (pos || 1), fpr: (sel.length - tp) / (neg || 1), prec: tp / (sel.length || 1) };
  };
  const tb = linked ? tA : tB;
  const a = m(A, tA),
    b = m(B, tb);
  const xs = linspace(-4, 4, 60);
  const dens = (g: { s: number }[]) => xs.map((x) => [x, g.filter((p) => Math.abs(p.s - x) < 0.0667).length / g.length] as [number, number]);
  return (
    <LabFrame title="Fairness: one model, two groups">
      <div className="labgrid">
        <div>
          <LineChart series={[{ name: "group A scores", pts: dens(A) }, { name: "group B scores", pts: dens(B) }]} xLabel="model score" yLabel="share" vLines={[{ x: tA, label: "A cut" }, ...(linked ? [] : [{ x: tB, label: "B cut" }])]} height={180} />
          <table className="compare">
            <thead>
              <tr>
                <th>metric</th>
                <th>group A</th>
                <th>group B</th>
                <th>gap</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["selection rate (demographic parity)", a.rate, b.rate],
                  ["true positive rate (equal opportunity)", a.tpr, b.tpr],
                  ["false positive rate", a.fpr, b.fpr],
                  ["precision (calibration-ish)", a.prec, b.prec],
                ] as [string, number, number][]
              ).map(([n, x, y]) => (
                <tr key={n}>
                  <td>{n}</td>
                  <td>{(x * 100).toFixed(1)}%</td>
                  <td>{(y * 100).toFixed(1)}%</td>
                  <td className={Math.abs(x - y) > 0.1 ? "bad" : ""}>{((x - y) * 100).toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="controls">
          <Slider label="Base rate of positives, group A" value={baseA} min={0.05} max={0.9} step={0.05} onChange={setBaseA} />
          <Slider label="Base rate of positives, group B" value={baseB} min={0.05} max={0.9} step={0.05} onChange={setBaseB} />
          <Slider label="Score bias against group B" value={shiftB} min={0} max={2} step={0.05} onChange={setShiftB} />
          <Toggle label="Same threshold for both groups" value={linked} onChange={setLinked} />
          <Slider label="Threshold (A)" value={tA} min={-3} max={3} step={0.05} onChange={setTA} />
          {!linked && <Slider label="Threshold (B)" value={tB} min={-3} max={3} step={0.05} onChange={setTB} />}
          <p className="muted small">Try to make every gap small at once. When base rates differ, you cannot equalize selection rate, TPR, FPR and precision together. That is a mathematical fact, so choosing a fairness definition is a value judgment that needs the people affected.</p>
        </div>
      </div>
    </LabFrame>
  );
}
