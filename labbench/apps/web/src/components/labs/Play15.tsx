import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean, softmax } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= Kernel trick: lift the data until a line separates it ================= */
export function KernelLiftLab() {
  const [lift, setLift] = useState(false);
  const [c, setC] = useState(1.5);
  const pts = useMemo(() => {
    const r = rng(31);
    return range(50).map((i) => (i % 2 ? { x: (r() - 0.5) * 2 * 0.95, y: 1 } : { x: (r() < 0.5 ? -1 : 1) * (1.4 + r() * 1.6), y: 0 }));
  }, []);
  const best1d = Math.max(...linspace(-3.5, 3.5, 120).flatMap((t) => [mean(pts.map((p) => ((p.x > t ? 1 : 0) === p.y ? 1 : 0))), mean(pts.map((p) => ((p.x > t ? 0 : 1) === p.y ? 1 : 0)))]));
  const accLift = mean(pts.map((p) => ((p.x * p.x < c ? 1 : 0) === p.y ? 1 : 0)));
  const series = (y: number, col: string, n: string) => ({ name: n, pts: pts.filter((p) => p.y === y).map((p) => [p.x, lift ? p.x * p.x : 0.3 + 0.4 * y] as [number, number]), color: col, dots: true, width: 0 });
  return (
    <LabFrame title="The kernel trick: no line separates this in 1D, but a line does after x → (x, x²)" actions={<button className="btn small" onClick={() => setLift((l) => !l)}>{lift ? "Back to 1D" : "Lift to 2D"}</button>}>
      <div className="labgrid">
        <div className="controls">
          {lift && <Slider label="Separating line at x² =" value={c} min={0} max={9} step={0.1} onChange={setC} />}
        </div>
        <div>
          <LineChart height={220} xLabel="x" yLabel={lift ? "x²" : ""} yDomain={lift ? [0, 9] : [0, 1]} series={[series(1, "#2a9d8f", "class 1 (middle)"), series(0, "#e76f51", "class 0 (outside)")]} hLines={lift ? [{ y: c, label: "separator", color: "var(--c-data)" }] : []} />
          <div className="stats">
            <Stat label="Best single cut in 1D" value={fmt(best1d * 100, 0) + "%"} tone={best1d > 0.95 ? "ok" : "bad"} />
            {lift && <Stat label="Straight line after lifting" value={fmt(accLift * 100, 0) + "%"} tone={accLift > 0.95 ? "ok" : "warn"} />}
          </div>
          <p className="muted small">The middle class is sandwiched between the other class on both sides, so no single threshold works. Adding the feature x² bends the line into a parabola, and now a flat line separates them. A kernel SVM does this implicitly, without ever computing the extra features.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Why attention divides by √d ================= */
export function ScaledDotLab() {
  const [d, setD] = useState(64);
  const [seed, setSeed] = useState(1);
  const [scale, setScale] = useState(true);
  const scores = useMemo(() => {
    const r = rng(seed * 97 + d);
    const q = range(d).map(() => gauss(r));
    return range(6).map(() => range(d).reduce((s, i) => s + q[i] * gauss(r), 0));
  }, [d, seed]);
  const logits = scale ? scores.map((s) => s / Math.sqrt(d)) : scores;
  const w = softmax(logits);
  const H = -w.reduce((s, v) => s + (v > 0 ? v * Math.log2(v) : 0), 0);
  return (
    <LabFrame title="Attention weights over 6 tokens: with and without the √d scaling" actions={<button className="btn small" onClick={() => setSeed((s) => s + 1)}>New random q, k</button>}>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Key/query dimension d" value={d} min={2} max={512} step={1} log onChange={setD} />
          <label className="toggle"><input type="checkbox" checked={scale} onChange={(e) => setScale(e.target.checked)} /> Divide scores by √d</label>
        </div>
        <div>
          <Bars items={w.map((v, i) => ({ label: `token ${i + 1} (raw score ${fmt(scores[i], 1)})`, value: v * 100, color: "var(--c-model)" }))} unit="%" digits={0} max={100} />
          <div className="stats">
            <Stat label="Largest weight" value={fmt(Math.max(...w) * 100, 0) + "%"} tone={Math.max(...w) > 0.98 ? "bad" : "ok"} />
            <Stat label="Spread of attention (entropy)" value={fmt(H, 2) + " / 2.58 bits"} tone={H < 0.2 ? "bad" : "ok"} />
            <Stat label="Spread of raw scores" value={"≈ " + fmt(Math.sqrt(d), 1)} />
          </div>
          <p className="muted small">A dot product of two random d-dimensional vectors has a typical size of √d. Big scores make softmax nearly one-hot, where gradients vanish and the model cannot learn which tokens to blend. Dividing by √d keeps the scores around size 1 for every d.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= A bottleneck removes noise ================= */
export function BottleneckDenoiseLab() {
  const [K, setK] = useState(6);
  const [sigma, setSigma] = useState(0.5);
  const N = 128;
  const { clean, noisy } = useMemo(() => {
    const r = rng(41);
    const clean = range(N).map((t) => Math.sin((2 * Math.PI * t) / N) + 0.5 * Math.sin((4 * Math.PI * t) / N + 1));
    return { clean, noisy: clean.map((v) => v + gauss(r) * sigma) };
  }, [sigma]);
  const recon = (K0: number) => {
    const out = new Array(N).fill(0);
    for (let k = 0; k < K0; k++) {
      let c = 0;
      for (let t = 0; t < N; t++) c += noisy[t] * Math.cos((Math.PI * k * (t + 0.5)) / N);
      c *= (k === 0 ? 1 : 2) / N;
      for (let t = 0; t < N; t++) out[t] += c * Math.cos((Math.PI * k * (t + 0.5)) / N);
    }
    return out;
  };
  const mse = (a: number[], b: number[]) => mean(a.map((v, i) => (v - b[i]) ** 2));
  const rec = recon(K);
  const errs = range(40).map((k) => [k + 1, mse(recon(k + 1), clean)] as [number, number]);
  const bestK = errs.reduce((b, e) => (e[1] < b[1] ? e : b))[0];
  return (
    <LabFrame title="An autoencoder's bottleneck: too narrow loses detail, too wide copies the noise">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Bottleneck size (numbers kept)" value={K} min={1} max={40} step={1} onChange={setK} />
          <Slider label="Noise in the input" value={sigma} min={0} max={1.5} step={0.05} onChange={setSigma} />
        </div>
        <div>
          <LineChart height={200} xLabel="time" series={[{ name: "clean", pts: clean.map((v, t) => [t, v] as [number, number]), color: "var(--muted)" }, { name: "noisy input", pts: noisy.map((v, t) => [t, v] as [number, number]), color: "#2f6fed", width: 1 }, { name: "reconstruction", pts: rec.map((v, t) => [t, v] as [number, number]), color: "var(--c-loss)" }]} />
          <LineChart height={110} xLabel="bottleneck size" yLabel="error vs clean" series={[{ name: "error", pts: errs, color: "var(--c-model)" }]} vLines={[{ x: K, label: "now" }, { x: bestK, label: "best", color: "var(--c-data)" }]} />
          <div className="stats">
            <Stat label="Error of the noisy input" value={fmt(mse(noisy, clean), 3)} />
            <Stat label="Error of the reconstruction" value={fmt(mse(rec, clean), 3)} tone={mse(rec, clean) < mse(noisy, clean) ? "ok" : "bad"} />
            <Stat label="Best bottleneck" value={bestK} />
          </div>
          <p className="muted small">Here the "encoder" keeps K smooth cosine components (a linear stand-in for a learned code). The clean signal needs only a few; noise needs many. A bottleneck of about the right size reconstructs better than the input itself, which is how denoising autoencoders work. Too small a code blurs the signal; too large simply copies the noise through.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Chain rule on a computation graph ================= */
export function ChainRuleLab() {
  const [a, setA] = useState(2);
  const [b, setB] = useState(-3);
  const [c, setC] = useState(4);
  const [g, setG] = useState("square");
  const act: Record<string, [(s: number) => number, (s: number) => number]> = { square: [(s) => s * s, (s) => 2 * s], tanh: [Math.tanh, (s) => 1 - Math.tanh(s) ** 2], relu: [(s) => Math.max(0, s), (s) => (s > 0 ? 1 : 0)] };
  const [f, df] = act[g];
  const F = (x: number, y: number, z: number) => f(x * y + z);
  const m = a * b, s = m + c, out = f(s), up = df(s);
  const grads = { a: up * b, b: up * a, c: up };
  const h = 1e-5;
  const num = { a: (F(a + h, b, c) - F(a - h, b, c)) / (2 * h), b: (F(a, b + h, c) - F(a, b - h, c)) / (2 * h), c: (F(a, b, c + h) - F(a, b, c - h)) / (2 * h) };
  return (
    <LabFrame title="Backprop by hand: out = g(a·b + c), gradients flow backwards">
      <div className="labgrid">
        <div className="controls">
          <Select label="Output function g" value={g} options={Object.keys(act)} onChange={setG} />
          <Slider label="a" value={a} min={-5} max={5} step={0.1} onChange={setA} />
          <Slider label="b" value={b} min={-5} max={5} step={0.1} onChange={setB} />
          <Slider label="c" value={c} min={-5} max={5} step={0.1} onChange={setC} />
        </div>
        <div>
          <svg viewBox="0 0 520 120" style={{ width: "100%" }}>
            {[["a", 20, 20, a], ["b", 20, 80, b], ["a·b", 150, 50, m], ["c", 150, 105, c], ["s = a·b + c", 290, 70, s], ["out", 440, 70, out]].map(([n, x, y, v], i) => (
              <g key={i}><rect x={Number(x) - 4} y={Number(y) - 16} width={n === "s = a·b + c" ? 110 : 64} height={32} rx={6} fill="none" stroke="currentColor" strokeOpacity={0.5} /><text x={Number(x)} y={Number(y) - 2} fontSize={11} fill="currentColor">{n as string}</text><text x={Number(x)} y={Number(y) + 11} fontSize={11} fill="#2f6fed">{fmt(Number(v), 2)}</text></g>
            ))}
            {[[84, 25, 146, 46], [84, 77, 146, 56], [214, 50, 286, 66], [214, 103, 286, 76], [400, 70, 436, 70]].map(([x1, y1, x2, y2], i) => <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="currentColor" strokeOpacity={0.4} />)}
          </svg>
          <table className="datatable" style={{ width: "100%", fontFamily: "monospace", fontSize: 13 }}>
            <thead><tr><th align="left">gradient</th><th>by chain rule</th><th>numerical check</th></tr></thead>
            <tbody>
              {(["a", "b", "c"] as const).map((k) => (
                <tr key={k}><td>∂out/∂{k}</td><td align="center">{fmt(grads[k], 4)}</td><td align="center" style={{ color: Math.abs(grads[k] - num[k]) < 1e-3 ? "#2a9d8f" : "#e76f51" }}>{fmt(num[k], 4)}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Backward pass: start with ∂out/∂s = g′(s) = {fmt(up, 3)} and multiply by each local derivative on the way back: through "+" it passes unchanged to c; through "×" it is multiplied by the other input (a's gradient uses b and vice versa). The numerical column nudges each input by a tiny amount: if the two columns agree, the backprop is right. This is called gradient checking. With ReLU and s &lt; 0, or tanh with large |s|, the gradient dies.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= GAN: generator vs optimal discriminator ================= */
const npdf = (x: number, m: number, s: number) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
export function GANMinimaxLab() {
  const [mu, setMu] = useState(-1);
  const [sg, setSg] = useState(0.5);
  const xs = linspace(-5, 6, 200);
  const dx = xs[1] - xs[0];
  const pr = xs.map((x) => npdf(x, 2, 0.8)), pf = xs.map((x) => npdf(x, mu, sg));
  const D = xs.map((_, i) => pr[i] / (pr[i] + pf[i] + 1e-12));
  const kl = (p: number[], q: number[]) => p.reduce((s, v, i) => s + (v > 1e-12 ? v * Math.log2(v / Math.max(q[i], 1e-12)) * dx : 0), 0);
  const m = pr.map((v, i) => (v + pf[i]) / 2);
  const js = 0.5 * kl(pr, m) + 0.5 * kl(pf, m);
  const dacc = 0.5 + pr.reduce((s, v, i) => s + Math.abs(v - pf[i]) * dx, 0) / 4;
  return (
    <LabFrame title="The GAN game: how well can the best possible discriminator tell fake from real?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Generator mean" value={mu} min={-3} max={5} step={0.1} onChange={setMu} />
          <Slider label="Generator spread" value={sg} min={0.2} max={3} step={0.1} onChange={setSg} />
        </div>
        <div>
          <LineChart height={210} xLabel="x" yDomain={[0, 1]} series={[{ name: "real data", pts: xs.map((x, i) => [x, Math.min(1, pr[i])] as [number, number]), color: "#2a9d8f" }, { name: "generator", pts: xs.map((x, i) => [x, Math.min(1, pf[i])] as [number, number]), color: "#e76f51" }, { name: "best discriminator D(x)", pts: xs.map((x, i) => [x, D[i]] as [number, number]), color: "var(--c-model)", dashed: true }]} />
          <div className="stats">
            <Stat label="Discriminator accuracy" value={fmt(dacc * 100, 0) + "%"} tone={dacc > 0.9 ? "bad" : dacc < 0.6 ? "ok" : "warn"} />
            <Stat label="Divergence (JS, bits)" value={fmt(js, 2)} tone={js < 0.1 ? "ok" : "warn"} />
          </div>
          <p className="muted small">The dashed line is the strongest discriminator possible: 1 where real data dominates and 0 where fakes do. When the generator is far from the data, the discriminator is nearly perfect and its answer hardly changes as the generator moves, so the generator gets almost no gradient (the classic GAN training failure). At the optimum the two curves match and the discriminator can only guess (50%).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Node-RED style routing ================= */
export function FlowRoutingLab() {
  const [hot, setHot] = useState(30);
  const [cold, setCold] = useState(18);
  const [seed, setSeed] = useState(1);
  const readings = useMemo(() => { const r = rng(seed * 11); return range(24).map(() => Math.round((24 + gauss(r) * 6) * 10) / 10); }, [seed]);
  const route = (t: number) => (t >= hot ? "alarm" : t <= cold ? "heater" : "log");
  const counts = { alarm: 0, heater: 0, log: 0 } as Record<string, number>;
  readings.forEach((t) => counts[route(t)]++);
  const col: Record<string, string> = { alarm: "#e76f51", heater: "#2f6fed", log: "#2a9d8f" };
  const last = readings[readings.length - 1];
  return (
    <LabFrame title="A switch node: route each message to the right output" actions={<button className="btn small" onClick={() => setSeed((s) => s + 1)}>New readings</button>}>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Alarm if temperature ≥" value={hot} min={22} max={40} step={0.5} onChange={setHot} />
          <Slider label="Heater if temperature ≤" value={cold} min={5} max={24} step={0.5} onChange={setCold} />
        </div>
        <div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
            {readings.map((t, i) => <span key={i} style={{ padding: "3px 7px", borderRadius: 6, background: col[route(t)], color: "#fff", fontSize: 12 }}>{t}</span>)}
          </div>
          <div className="stats">
            <Stat label="→ alarm output" value={counts.alarm} tone={counts.alarm ? "bad" : "ok"} />
            <Stat label="→ heater output" value={counts.heater} />
            <Stat label="→ log output" value={counts.log} tone="ok" />
          </div>
          <pre style={{ padding: 8, borderRadius: 6, background: "var(--panel2, rgba(128,128,128,.12))", overflowX: "auto" }}><code>{`msg = { payload: ${last}, topic: "kitchen/temperature" }\nswitch rule: ≥ ${hot} → output 1, ≤ ${cold} → output 2, otherwise → output 3\nrouted to: ${route(last)}`}</code></pre>
          <p className="muted small">Each message that arrives is tested against the switch rules in order and sent out of the matching port to the next node. If the thresholds overlap or leave a gap, messages can match two rules or none, so check the boundaries. A message that matches nothing is silently dropped.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Comparing experiment runs ================= */
export function RunCompareLab() {
  const [batches, setBatches] = useState<Record<string, boolean>>({ "16": true, "64": true, "256": true });
  const runs = useMemo(() => {
    const r = rng(77);
    return range(45).map((i) => { const batch = [16, 64, 256][i % 3]; const lr = -4.6 + r() * 3.4; const opt = -3 + 0.3 * Math.log2(batch / 64); const acc = 0.62 + 0.3 * Math.exp(-(((lr - opt) / 0.7) ** 2)) + gauss(r) * 0.012; return { batch, lr, acc, id: i }; });
  }, []);
  const shown = runs.filter((x) => batches[String(x.batch)]);
  const best = shown.reduce((b, x) => (x.acc > b.acc ? x : b), shown[0] ?? { acc: 0, lr: 0, batch: 0, id: 0 });
  const colors: Record<number, string> = { 16: "#e76f51", 64: "#2f6fed", 256: "#2a9d8f" };
  return (
    <LabFrame title="Compare 45 tracked runs: which setting actually matters?">
      <div className="labgrid">
        <div className="controls">
          {Object.keys(batches).map((k) => <label key={k} className="toggle"><input type="checkbox" checked={batches[k]} onChange={() => setBatches((p) => ({ ...p, [k]: !p[k] }))} /> batch size {k}</label>)}
        </div>
        <div>
          <LineChart height={220} xLabel="log10 learning rate" yLabel="validation accuracy" yDomain={[0.55, 1]} series={[16, 64, 256].filter((b) => batches[String(b)]).map((b) => ({ name: "batch " + b, pts: runs.filter((x) => x.batch === b).map((x) => [x.lr, x.acc] as [number, number]), color: colors[b], dots: true, width: 0 }))} />
          <div className="stats">
            <Stat label="Runs shown" value={shown.length} />
            <Stat label="Best accuracy" value={fmt(best.acc * 100, 1) + "%"} tone="ok" />
            <Stat label="Best run: lr, batch" value={`10^${fmt(best.lr, 1)}, ${best.batch}`} />
          </div>
          <p className="muted small">Plotting every run against one hyperparameter shows the shape: accuracy rises and falls with learning rate, and each batch size peaks at a different value (larger batches prefer larger rates). A table of best runs would have hidden that. Tracking tools record parameters and metrics for exactly this kind of comparison.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Occlusion: which words drove the prediction? ================= */
const WORDS = ["the", "battery", "life", "is", "not", "great", "but", "the", "screen", "is", "amazing"];
const WT: Record<string, number> = { great: 1.5, amazing: 2, battery: 0.1, life: 0.1 };
const scoreOf = (on: boolean[]) => on.reduce((s, o, i) => {
  if (!o) return s;
  const w = WORDS[i];
  if (w === "great" && on[4]) return s - 1.2;
  return s + (WT[w] ?? 0);
}, 0);
export function OcclusionLab() {
  const [on, setOn] = useState<boolean[]>(WORDS.map(() => true));
  const full = scoreOf(on);
  const imp = WORDS.map((_, i) => (on[i] ? full - scoreOf(on.map((o, j) => (j === i ? false : o))) : 0));
  const scale = Math.max(1, ...imp.map(Math.abs));
  return (
    <LabFrame title="Occlusion: delete a word, see how much the sentiment score changes">
      <p className="muted small" style={{ marginTop: 0 }}>Click words to remove or restore them.</p>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {WORDS.map((w, i) => <button key={i} className={"btn small" + (on[i] ? " primary" : "")} style={{ opacity: on[i] ? 1 : 0.4, textDecoration: on[i] ? "none" : "line-through" }} onClick={() => setOn((p) => p.map((v, j) => (j === i ? !v : v)))}>{w}</button>)}
      </div>
      <div style={{ margin: "10px 0" }}>
        {WORDS.map((w, i) => on[i] && (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, margin: "2px 0" }}>
            <span style={{ width: 80, fontFamily: "monospace" }}>{w}</span>
            <div style={{ flex: 1, position: "relative", height: 12, background: "var(--panel2, rgba(128,128,128,.12))", borderRadius: 3 }}>
              <div style={{ position: "absolute", top: 0, bottom: 0, left: imp[i] >= 0 ? "50%" : `${50 - (Math.abs(imp[i]) / scale) * 50}%`, width: `${(Math.abs(imp[i]) / scale) * 50}%`, background: imp[i] >= 0 ? "#2a9d8f" : "#e76f51", borderRadius: 3 }} />
            </div>
            <span style={{ width: 50, textAlign: "right", fontSize: 12 }}>{fmt(imp[i], 1)}</span>
          </div>
        ))}
      </div>
      <div className="stats">
        <Stat label="Sentiment score" value={fmt(full, 2)} tone={full > 0 ? "ok" : "bad"} />
        <Stat label="Verdict" value={full > 0 ? "positive" : "negative"} tone={full > 0 ? "ok" : "bad"} />
      </div>
      <p className="muted small">Each bar is how much the score drops (or rises) if that word is removed. Remove "not" and "great" flips from helping to hurting the review. Occlusion is the simplest attribution method: it needs no gradients, but it can miss interactions when two words matter only together, and it costs one extra model run per word.</p>
    </LabFrame>
  );
}

/* ================= Persistence: delay vs false alarms ================= */
export function PersistenceLab() {
  const [shift, setShift] = useState(2);
  const [thr, setThr] = useState(2);
  const [k, setK] = useState(3);
  const [seed, setSeed] = useState(1);
  const N = 500, T0 = 300;
  const x = useMemo(() => { const r = rng(seed * 5); return range(N).map((t) => gauss(r) + (t >= T0 ? shift : 0)); }, [shift, seed]);
  let run = 0;
  const alerts: number[] = [];
  let armed = true;
  x.forEach((v, t) => { run = v > thr ? run + 1 : 0; if (run >= k && armed) { alerts.push(t); armed = false; } if (run === 0) armed = true; });
  const falseAlarms = alerts.filter((t) => t < T0).length;
  const first = alerts.find((t) => t >= T0 - (k - 1));
  const delay = first !== undefined ? first - T0 : null;
  return (
    <LabFrame title="Require k bad readings in a row: fewer false alarms, slower detection" actions={<button className="btn small" onClick={() => setSeed((s) => s + 1)}>New noise</button>}>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Fault size (shift in signal)" value={shift} min={0.5} max={5} step={0.1} onChange={setShift} />
          <Slider label="Alert threshold" value={thr} min={0.5} max={4} step={0.1} onChange={setThr} />
          <Slider label="Consecutive readings required" value={k} min={1} max={10} step={1} onChange={setK} />
        </div>
        <div>
          <LineChart height={200} xLabel="time" series={[{ name: "reading", pts: x.map((v, t) => [t, v] as [number, number]), color: "var(--muted)", width: 1 }]} hLines={[{ y: thr, label: "threshold", color: "var(--c-loss)" }]} vLines={[{ x: T0, label: "fault starts", color: "var(--c-data)" }, ...alerts.slice(0, 12).map((t) => ({ x: t, color: "#e76f51" }))]} />
          <div className="stats">
            <Stat label="False alarms before the fault" value={falseAlarms} tone={falseAlarms === 0 ? "ok" : "bad"} />
            <Stat label="Detection delay" value={delay === null ? "missed" : delay <= 0 ? "immediate" : delay + " readings"} tone={delay === null ? "bad" : "ok"} />
          </div>
          <p className="muted small">Noise crosses the threshold in single, isolated readings, while a real fault crosses it again and again. Requiring k in a row removes most false alarms at the price of about k − 1 extra readings of delay. A small fault close to the threshold may never produce a run long enough, so you trade delay, false alarms and misses against each other.</p>
        </div>
      </div>
    </LabFrame>
  );
}
