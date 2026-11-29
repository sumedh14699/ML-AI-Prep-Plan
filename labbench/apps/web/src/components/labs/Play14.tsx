import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean, std } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= InfoNCE contrastive loss ================= */
export function InfoNCELab() {
  const [tau, setTau] = useState(0.1);
  const [sPos, setSPos] = useState(0.8);
  const [sNeg, setSNeg] = useState(0.1);
  const [N, setN] = useState(255);
  const spread = 0.2;
  const loss = (t: number) => {
    const pos = Math.exp(sPos / t);
    const neg = N * Math.exp(sNeg / t + (spread * spread) / (2 * t * t));
    return Math.log((pos + neg) / pos);
  };
  const pPos = (() => { const pos = Math.exp(sPos / tau); return pos / (pos + N * Math.exp(sNeg / tau + (spread * spread) / (2 * tau * tau))); })();
  const ts = linspace(0.03, 1, 80);
  return (
    <LabFrame title="InfoNCE: pull the matching pair together, push the other items away">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Temperature τ" value={tau} min={0.03} max={1} step={0.01} onChange={setTau} />
          <Slider label="Similarity of the matching pair" value={sPos} min={-0.2} max={1} step={0.05} onChange={setSPos} />
          <Slider label="Average similarity of other items" value={sNeg} min={-0.2} max={0.9} step={0.05} onChange={setSNeg} />
          <Slider label="Other items in the batch" value={N} min={1} max={4095} step={1} log onChange={setN} />
        </div>
        <div>
          <LineChart height={200} xLabel="temperature τ" yLabel="loss" series={[{ name: "loss", pts: ts.map((t) => [t, Math.min(loss(t), 15)] as [number, number]), color: "var(--c-loss)" }]} vLines={[{ x: tau, label: "now" }]} hLines={[{ y: Math.log(N + 1), label: "chance level", color: "var(--muted)" }]} />
          <div className="stats">
            <Stat label="Loss" value={fmt(loss(tau), 2)} tone={loss(tau) < 0.5 ? "ok" : loss(tau) > Math.log(N + 1) * 0.9 ? "bad" : "warn"} />
            <Stat label="Chance of picking the true partner" value={fmt(pPos * 100, 1) + "%"} />
            <Stat label="Chance level of loss" value={fmt(Math.log(N + 1), 2)} />
          </div>
          <p className="muted small">The loss is the cross-entropy of "which of these N + 1 items is my partner?". More items in the batch make the task harder and the signal stronger, which is why contrastive training likes huge batches. Low τ sharpens the focus on the hardest negatives (very similar impostors) but is unstable; high τ treats all negatives alike.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Ablation tables with redundancy ================= */
const GAIN = { A: 3 } as const;
const bc = (b: boolean, c: boolean) => (b && c ? 2.5 : b || c ? 2 : 0);
export function AblationTableLab() {
  const [runs, setRuns] = useState(5);
  const [sd, setSd] = useState(0.6);
  const rows = useMemo(() => {
    const r = rng(23);
    const out: { A: boolean; B: boolean; C: boolean; m: number; se: number }[] = [];
    for (const A of [true, false]) for (const B of [true, false]) for (const C of [true, false]) {
      const xs = range(runs).map(() => 70 + (A ? GAIN.A : 0) + bc(B, C) + gauss(r) * sd);
      out.push({ A, B, C, m: mean(xs), se: runs > 1 ? std(xs) / Math.sqrt(runs) : 0 });
    }
    return out;
  }, [runs, sd]);
  const get = (A: boolean, B: boolean, C: boolean) => rows.find((x) => x.A === A && x.B === B && x.C === C)!;
  const full = get(true, true, true);
  const drop = (A: boolean, B: boolean, C: boolean) => get(A, B, C).m - full.m;
  const items: [string, number][] = [["remove augmentation (A)", drop(false, true, true)], ["remove warm-up (B)", drop(true, false, true)], ["remove EMA weights (C)", drop(true, true, false)], ["remove both B and C", drop(true, false, false)]];
  return (
    <LabFrame title="Ablation study: why one-at-a-time removal can mislead">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Runs per configuration (seeds)" value={runs} min={1} max={30} step={1} onChange={setRuns} />
          <Slider label="Run-to-run noise (std, points)" value={sd} min={0.1} max={2} step={0.1} onChange={setSd} />
          <p className="muted small">Hidden truth: A adds 3 points. B and C each add 2 but do the same job: with both you only get 2.5.</p>
        </div>
        <div>
          <table className="datatable" style={{ width: "100%", fontSize: 13 }}>
            <thead><tr><th align="left">change vs full model</th><th>accuracy change</th></tr></thead>
            <tbody>
              {items.map(([n, v]) => (
                <tr key={n}><td>{n}</td><td align="center" style={{ color: Math.abs(v) < 1 ? "#e9c46a" : v < 0 ? "#e76f51" : "inherit", fontWeight: 600 }}>{fmt(v, 2)}</td></tr>
              ))}
            </tbody>
          </table>
          <div className="stats">
            <Stat label="Full model" value={fmt(full.m, 1) + " ± " + fmt(full.se, 1)} />
            <Stat label="Noise level (std error)" value={fmt(full.se, 2)} tone={full.se < 0.3 ? "ok" : "warn"} />
          </div>
          <p className="muted small">Removing B alone or C alone costs only about half a point, so each looks useless. Remove both and you lose 2.5 points: they were redundant, covering for each other. Also compare each drop with the standard error; with few seeds, differences of half a point are indistinguishable from noise.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Unit cost vs volume ================= */
export function PriceBreakLab() {
  const [bom, setBom] = useState(6);
  const [asm, setAsm] = useState(1.5);
  const [tool, setTool] = useState(8000);
  const [cert, setCert] = useState(5000);
  const [logV, setLogV] = useState(3);
  const unit = (v: number) => Math.max(bom * 0.55, bom * (1 - 0.1 * Math.log10(Math.max(v, 10) / 10))) + asm + (tool + cert + 1500) / v;
  const pts = linspace(1, 5, 60).map((l) => [l, unit(10 ** l)] as [number, number]);
  const v = 10 ** logV;
  const fixedShare = ((tool + cert + 1500) / v / unit(v)) * 100;
  return (
    <LabFrame title="Cost per unit as production volume grows">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Parts cost at 10 units" value={bom} min={1} max={40} step={0.5} unit=" $" onChange={setBom} />
          <Slider label="Assembly and test per unit" value={asm} min={0.2} max={10} step={0.1} unit=" $" onChange={setAsm} />
          <Slider label="Enclosure tooling (one-off)" value={tool} min={0} max={30000} step={500} unit=" $" onChange={setTool} />
          <Slider label="Certification (one-off)" value={cert} min={0} max={30000} step={500} unit=" $" onChange={setCert} />
          <Slider label="Production volume (log10)" value={logV} min={1} max={5} step={0.1} onChange={setLogV} />
        </div>
        <div>
          <LineChart height={210} xLabel="log10 of units built" yLabel="cost per unit ($)" series={[{ name: "unit cost", pts, color: "var(--c-loss)" }]} vLines={[{ x: logV, label: fmt(v, 0) + " units" }]} />
          <div className="stats">
            <Stat label="Cost per unit" value={"$" + fmt(unit(v), 2)} />
            <Stat label="One-off costs share" value={fmt(fixedShare, 0) + "%"} tone={fixedShare > 50 ? "bad" : "ok"} />
            <Stat label="Total project cost" value={"$" + fmt(unit(v) * v, 0)} />
          </div>
          <p className="muted small">At small volume the one-off costs (tooling, certification, setup) dominate each unit; at large volume part price breaks and assembly efficiency dominate. This is why prototypes use dev boards and 3D-printed boxes, and why a product with 100 units a year may never justify injection moulding.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Group-by explorer ================= */
const ROWS = [
  { room: "kitchen", sensor: "s1", hour: 7, temp: 24.1 },
  { room: "kitchen", sensor: "s1", hour: 13, temp: 27.8 },
  { room: "kitchen", sensor: "s2", hour: 19, temp: 26.2 },
  { room: "garage", sensor: "s3", hour: 7, temp: 14.0 },
  { room: "garage", sensor: "s3", hour: 13, temp: 19.5 },
  { room: "garage", sensor: "s4", hour: 19, temp: 17.2 },
  { room: "bedroom", sensor: "s5", hour: 7, temp: 20.3 },
  { room: "bedroom", sensor: "s5", hour: 13, temp: 22.1 },
  { room: "bedroom", sensor: "s6", hour: 19, temp: 21.4 },
  { room: "bedroom", sensor: "s6", hour: 22, temp: 19.8 },
];
export function GroupByLab() {
  const [key, setKey] = useState("room");
  const [agg, setAgg] = useState("mean");
  const [minT, setMinT] = useState(0);
  const kept = ROWS.filter((r) => r.temp > minT);
  const groups = new Map<string, number[]>();
  kept.forEach((r) => { const k = String((r as Record<string, string | number>)[key]); groups.set(k, [...(groups.get(k) ?? []), r.temp]); });
  const f = (xs: number[]) => (agg === "mean" ? mean(xs) : agg === "max" ? Math.max(...xs) : agg === "min" ? Math.min(...xs) : xs.length);
  const code = `${minT > 0 ? `df[df.temp > ${minT}]` : "df"}.groupby("${key}")["temp"].${agg}()`;
  return (
    <LabFrame title="Group-by in pandas: split, apply, combine">
      <div className="labgrid">
        <div className="controls">
          <Select label="Group by" value={key} options={["room", "sensor", "hour"]} onChange={setKey} />
          <Select label="Aggregate temp with" value={agg} options={["mean", "max", "min", "count"]} onChange={setAgg} />
          <Slider label="Keep only rows with temp above" value={minT} min={0} max={26} step={1} unit=" °C" onChange={setMinT} />
        </div>
        <div>
          <pre style={{ padding: 8, borderRadius: 6, background: "var(--panel2, rgba(128,128,128,.12))", overflowX: "auto" }}><code>{code}</code></pre>
          <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
            <table className="datatable" style={{ fontSize: 12 }}>
              <thead><tr><th>room</th><th>sensor</th><th>hour</th><th>temp</th></tr></thead>
              <tbody>{ROWS.map((r, i) => <tr key={i} style={{ opacity: r.temp > minT ? 1 : 0.3 }}><td>{r.room}</td><td>{r.sensor}</td><td>{r.hour}</td><td>{r.temp}</td></tr>)}</tbody>
            </table>
            <table className="datatable" style={{ fontSize: 13 }}>
              <thead><tr><th>{key}</th><th>{agg}</th></tr></thead>
              <tbody>{[...groups.entries()].sort().map(([k, xs]) => <tr key={k}><td>{k}</td><td><b>{fmt(f(xs), agg === "count" ? 0 : 1)}</b></td></tr>)}</tbody>
            </table>
          </div>
          <p className="muted small">Pandas splits the (filtered) rows into one bucket per key, applies the aggregate to each bucket and combines the results into a new table. The filter runs first, so a group with no remaining rows disappears entirely.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Edge-vision frame budget ================= */
const MODELS: Record<string, number> = { "MobileNet-SSD (small)": 45, "YOLO nano": 90, "YOLO small": 240, "YOLO medium": 600 };
export function FpsBudgetLab() {
  const [model, setModel] = useState("YOLO nano");
  const [accel, setAccel] = useState(false);
  const [pipe, setPipe] = useState(false);
  const [cap, setCap] = useState(15);
  const [pre, setPre] = useState(10);
  const [post, setPost] = useState(8);
  const inf = MODELS[model] / (accel ? 6 : 1);
  const stages = [["capture", cap], ["resize + normalize", pre], ["inference", inf], ["NMS + draw", post]] as [string, number][];
  const total = stages.reduce((s, [, v]) => s + v, 0);
  const slowest = Math.max(...stages.map(([, v]) => v));
  const fps = 1000 / (pipe ? slowest : total);
  return (
    <LabFrame title="Frame-time budget on a Raspberry Pi: where do the milliseconds go?">
      <div className="labgrid">
        <div className="controls">
          <Select label="Model" value={model} options={Object.keys(MODELS)} onChange={setModel} />
          <label className="toggle"><input type="checkbox" checked={accel} onChange={(e) => setAccel(e.target.checked)} /> Add an accelerator (≈6× faster inference)</label>
          <label className="toggle"><input type="checkbox" checked={pipe} onChange={(e) => setPipe(e.target.checked)} /> Run stages in parallel threads (pipeline)</label>
          <Slider label="Camera capture" value={cap} min={2} max={60} step={1} unit=" ms" onChange={setCap} />
          <Slider label="Resize + normalize" value={pre} min={1} max={40} step={1} unit=" ms" onChange={setPre} />
          <Slider label="Post-processing + drawing" value={post} min={1} max={40} step={1} unit=" ms" onChange={setPost} />
        </div>
        <div>
          <Bars items={stages.map(([label, value], i) => ({ label, value, color: ["#2a9d8f", "#2f6fed", "#e76f51", "#e9c46a"][i] }))} unit=" ms" digits={0} />
          <div className="stats">
            <Stat label="Frames per second" value={fmt(fps, 1)} tone={fps >= 15 ? "ok" : fps >= 5 ? "warn" : "bad"} />
            <Stat label="Delay camera → result" value={fmt(total, 0) + " ms"} />
            <Stat label="Bottleneck" value={stages.reduce((b, s) => (s[1] > b[1] ? s : b))[0]} />
          </div>
          <p className="muted small">Run in sequence, the frame time is the sum of every stage. Run as a pipeline, throughput is set by the slowest stage alone, but each frame still takes the full sum to come out (latency does not improve). Speeding up a non-bottleneck stage changes nothing in a pipeline, so measure first.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Learning-rate range test ================= */
export function LRRangeLab() {
  const [logLr, setLogLr] = useState(-1.3);
  const [cond, setCond] = useState(20);
  const lr = 10 ** logLr;
  const run = (l: number, steps: number) => {
    let a = 1, b = 1;
    const out: [number, number][] = [];
    for (let t = 0; t <= steps; t++) {
      out.push([t, 0.5 * (a * a + cond * b * b) + 0.02]);
      a -= l * a;
      b -= l * cond * b;
      if (!isFinite(a) || Math.abs(a) > 1e6 || Math.abs(b) > 1e6) { a = 1e6; b = 1e6; }
    }
    return out;
  };
  const curve = run(lr, 60);
  const sweep = linspace(-4, 0, 60).map((e) => [e, Math.min(Math.log10(run(10 ** e, 40)[40][1]), 6)] as [number, number]);
  const final = curve[60][1];
  const verdict = lr > 2 / cond ? "diverges" : lr > 1.2 / cond ? "oscillates" : final < 0.05 ? "converges" : "too slow";
  return (
    <LabFrame title="Learning-rate range test: sweep the rate, find the stable zone">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Learning rate (log10)" value={logLr} min={-4} max={0} step={0.05} onChange={setLogLr} />
          <Slider label="Curvature ratio (how stretched the loss valley is)" value={cond} min={1} max={100} step={1} onChange={setCond} />
        </div>
        <div>
          <LineChart height={160} xLabel="log10 learning rate" yLabel="log10 loss after 40 steps" series={[{ name: "range test", pts: sweep, color: "var(--c-model)" }]} vLines={[{ x: logLr, label: "now" }, { x: Math.log10(2 / cond), label: "stability limit", color: "var(--c-loss)" }]} />
          <LineChart height={140} xLabel="step" yLabel="loss" series={[{ name: `lr = ${lr.toPrecision(2)}`, pts: curve.map(([t, v]) => [t, Math.min(v, 50)] as [number, number]), color: "var(--c-loss)" }]} />
          <div className="stats">
            <Stat label="Learning rate" value={lr.toPrecision(2)} />
            <Stat label="Behaviour" value={verdict} tone={verdict === "converges" ? "ok" : verdict === "too slow" ? "warn" : "bad"} />
            <Stat label="Loss after 60 steps" value={fmt(final, 3)} />
          </div>
          <p className="muted small">Gradient descent is stable only below 2 divided by the steepest curvature. The steep direction caps the rate while the flat direction crawls, so a stretched valley (high ratio) makes training both fragile and slow; that is what momentum, Adam and normalization are for. In practice you sweep the rate once, then choose a value a bit below where the loss stops improving.</p>
        </div>
      </div>
    </LabFrame>
  );
}
