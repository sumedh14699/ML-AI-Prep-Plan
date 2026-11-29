import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, mean, std } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat, Toggle } from "../ui/Controls";

/* ================= Bayes: why a positive test is often a false alarm ================= */
export function BayesLab() {
  const [prev, setPrev] = useState(0.01);
  const [sens, setSens] = useState(0.95);
  const [spec, setSpec] = useState(0.95);
  const N = 1000;
  const sick = Math.round(N * prev);
  const tp = Math.round(sick * sens);
  const fp = Math.round((N - sick) * (1 - spec));
  const ppv = tp + fp ? tp / (tp + fp) : 0;
  // order: true positives, false negatives, false positives, true negatives
  const cells = [
    ...range(tp).map(() => "tp"),
    ...range(sick - tp).map(() => "fn"),
    ...range(fp).map(() => "fp"),
    ...range(N - sick - fp).map(() => "tn"),
  ];
  const col: Record<string, string> = { tp: "#2a9d8f", fn: "#e9c46a", fp: "#e76f51", tn: "var(--border, #ddd)" };
  return (
    <LabFrame title="1000 people, one test: what does a positive mean?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Condition prevalence" value={prev} min={0.001} max={0.5} step={0.001} digits={3} onChange={setPrev} />
          <Slider label="Sensitivity (catches the sick)" value={sens} min={0.5} max={1} step={0.01} onChange={setSens} />
          <Slider label="Specificity (clears the healthy)" value={spec} min={0.5} max={1} step={0.01} onChange={setSpec} />
        </div>
        <div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(50, 1fr)", gap: 2, maxWidth: 520 }}>
            {cells.map((c, i) => (
              <span key={i} style={{ aspectRatio: "1", borderRadius: 2, background: col[c] }} />
            ))}
          </div>
          <div className="stats">
            <Stat label="True positives" value={tp} tone="ok" />
            <Stat label="False positives" value={fp} tone="bad" />
            <Stat label="Chance a positive is real" value={fmt(ppv * 100, 0) + "%"} tone={ppv > 0.8 ? "ok" : ppv < 0.5 ? "bad" : "warn"} />
          </div>
          <p className="muted small">Green: sick and flagged. Orange: healthy but flagged. Yellow: sick but missed. With a rare condition even a 95%-accurate test flags mostly healthy people, because there are so many more of them. The same maths applies to an anomaly alarm on a machine that rarely fails.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Central limit theorem ================= */
export function CLTLab() {
  const [dist, setDist] = useState("exponential");
  const [n, setN] = useState(5);
  const draw = (r: () => number) => (dist === "uniform" ? r() : dist === "exponential" ? -Math.log(1 - r()) : r() < 0.5 ? gauss(r) * 0.2 : 3 + gauss(r) * 0.2);
  const { means, raw } = useMemo(() => {
    const r = rng(21);
    const raw = range(4000).map(() => draw(r));
    const means = range(2000).map(() => mean(range(n).map(() => draw(r))));
    return { means, raw };
  }, [dist, n]);
  const hist = (xs: number[], lo: number, hi: number, bins = 40) => {
    const h = new Array(bins).fill(0);
    xs.forEach((x) => {
      const k = Math.floor(((x - lo) / (hi - lo)) * bins);
      if (k >= 0 && k < bins) h[k]++;
    });
    const m = Math.max(...h) || 1;
    return h.map((c, i) => [lo + ((i + 0.5) * (hi - lo)) / bins, c / m] as [number, number]);
  };
  const lo = Math.min(...raw),
    hi = Math.max(...raw);
  const sd = std(raw);
  return (
    <LabFrame title="Averages become bell-shaped, whatever the data looks like">
      <div className="labgrid">
        <div className="controls">
          <Select label="Shape of the raw data" value={dist} options={["uniform", "exponential", "bimodal"]} onChange={setDist} />
          <Slider label="Values averaged together (n)" value={n} min={1} max={60} step={1} onChange={setN} />
        </div>
        <div>
          <LineChart
            height={210}
            xLabel="value"
            yLabel="relative frequency"
            series={[
              { name: "raw data", pts: hist(raw, lo, hi), color: "var(--muted)" },
              { name: `means of ${n}`, pts: hist(means, lo, hi), color: "var(--c-loss)" },
            ]}
          />
          <div className="stats">
            <Stat label="Spread of raw data" value={fmt(sd, 2)} />
            <Stat label="Spread of the means" value={fmt(std(means), 2)} tone="ok" />
            <Stat label="Predicted σ / √n" value={fmt(sd / Math.sqrt(n), 2)} />
          </div>
          <p className="muted small">The red curve narrows like 1/√n and turns bell-shaped even for lumpy data. That is why averaging sensor readings cuts noise, and also why you need four times the samples to halve the error.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Vanishing and exploding gradients through time ================= */
export function GradFlowLab() {
  const [factor, setFactor] = useState(0.8);
  const [gate, setGate] = useState(0.97);
  const [T, setT] = useState(40);
  const pts = (f: number) => range(T + 1).map((t) => [t, Math.max(1e-12, f ** t)] as [number, number]);
  const end = factor ** T;
  return (
    <LabFrame title="How far back can a gradient travel?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Plain RNN: factor per step (|w · tanh′|)" value={factor} min={0.5} max={1.3} step={0.01} onChange={setFactor} />
          <Slider label="Gated cell: forget gate" value={gate} min={0.8} max={1} step={0.005} digits={3} onChange={setGate} />
          <Slider label="Steps back in time" value={T} min={5} max={100} step={1} onChange={setT} />
        </div>
        <div>
          <LineChart
            height={210}
            logY
            xLabel="steps back"
            yLabel="gradient size"
            series={[
              { name: "plain RNN", pts: pts(factor), color: "var(--c-loss)" },
              { name: "gated (LSTM-like)", pts: pts(gate), color: "var(--c-data)" },
            ]}
            hLines={[{ y: 1, label: "1", color: "var(--muted)" }]}
          />
          <div className="stats">
            <Stat label={`RNN gradient after ${T} steps`} value={end > 1e6 || end < 1e-3 ? end.toExponential(1) : fmt(end, 3)} tone={end < 1e-3 ? "bad" : end > 1e3 ? "bad" : "ok"} />
            <Stat label="Gated gradient" value={fmt(gate ** T, 3)} tone={gate ** T > 0.05 ? "ok" : "warn"} />
            <Stat label="Verdict" value={end < 1e-3 ? "Vanished" : end > 1e3 ? "Exploded" : "Healthy"} tone={end < 1e-3 || end > 1e3 ? "bad" : "ok"} />
          </div>
          <p className="muted small">Backprop through time multiplies one factor per step, so anything below 1 decays exponentially and anything above 1 blows up. Gates keep the factor near 1 on the memory path, which is what lets LSTMs learn long-range patterns. Clipping handles the exploding side.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Timer / prescaler arithmetic ================= */
export function TimerMathLab() {
  const [clk, setClk] = useState(16);
  const [bits, setBits] = useState(16);
  const [pre, setPre] = useState(64);
  const [top, setTop] = useState(25000);
  const [target, setTarget] = useState(10);
  const maxTop = 2 ** bits - 1;
  const topC = Math.min(top, maxTop);
  const tickHz = (clk * 1e6) / pre;
  const freq = tickHz / (topC + 1);
  // best settings for the target frequency using standard prescalers
  const best = [1, 8, 64, 256, 1024]
    .map((p) => {
      const t = Math.round((clk * 1e6) / p / target) - 1;
      const ok = t >= 1 && t <= maxTop;
      const real = (clk * 1e6) / p / (t + 1);
      return { p, t, ok, real, err: Math.abs(real - target) / target };
    })
    .filter((b) => b.ok)
    .sort((a, b) => a.err - b.err || a.p - b.p)[0];
  return (
    <LabFrame title="Timer maths: clock, prescaler and period">
      <div className="labgrid">
        <div className="controls">
          <Slider label="CPU clock" value={clk} min={1} max={240} step={1} unit=" MHz" onChange={setClk} />
          <Select label="Timer width" value={String(bits)} options={["8", "16", "32"]} onChange={(v) => setBits(+v)} />
          <Select label="Prescaler" value={String(pre)} options={["1", "8", "64", "256", "1024"]} onChange={(v) => setPre(+v)} />
          <Slider label="Count to (period register)" value={topC} min={1} max={Math.min(maxTop, 65535)} step={1} onChange={setTop} />
          <Slider label="Target interrupt rate" value={target} min={1} max={5000} step={1} unit=" Hz" onChange={setTarget} />
        </div>
        <div>
          <div className="stats">
            <Stat label="Timer tick" value={fmt(1e6 / tickHz, 3) + " µs"} />
            <Stat label="Interrupt rate" value={fmt(freq, freq < 10 ? 3 : 1) + " Hz"} />
            <Stat label="Interval" value={fmt(1000 / freq, 2) + " ms"} />
          </div>
          <h4 style={{ margin: "14px 0 4px" }}>Settings for {target} Hz</h4>
          {best ? (
            <div className="stats">
              <Stat label="Prescaler" value={best.p} tone="ok" />
              <Stat label="Count to" value={best.t} tone="ok" />
              <Stat label="Actual rate" value={fmt(best.real, 3) + " Hz"} tone={best.err < 0.001 ? "ok" : "warn"} />
              <Stat label="Error" value={fmt(best.err * 1e6, 0) + " ppm"} />
            </div>
          ) : (
            <p className="muted">No standard prescaler fits this target in a {bits}-bit timer. Use a wider timer or cascade a software counter.</p>
          )}
          <p className="muted small">Rate = clock ÷ prescaler ÷ (count + 1). A bigger prescaler reaches slow rates but coarsens the resolution; a wider timer gives you both. Pick the smallest prescaler that fits for the best accuracy.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Rate-monotonic scheduling ================= */
type Task = { name: string; period: number; wcet: number; color: string };
export function SchedulabilityLab() {
  const [tasks, setTasks] = useState<Task[]>([
    { name: "sensor", period: 5, wcet: 1, color: "#2a9d8f" },
    { name: "radio", period: 10, wcet: 3, color: "#2f6fed" },
    { name: "logging", period: 20, wcet: 5, color: "#e9c46a" },
  ]);
  const set = (i: number, k: "period" | "wcet", v: number) =>
    setTasks((prev) => prev.map((t, j) => (j === i ? { ...t, [k]: k === "wcet" ? Math.min(v, t.period) : v, ...(k === "period" && v < t.wcet ? { wcet: v } : {}) } : t)));
  const sim = useMemo(() => {
    const H = 40;
    const order = tasks.map((_, i) => i).sort((a, b) => tasks[a].period - tasks[b].period);
    const rem = tasks.map(() => 0);
    const slots: number[] = [];
    const missed: number[] = [];
    for (let t = 0; t < H; t++) {
      tasks.forEach((k, i) => {
        if (t % k.period === 0) {
          if (rem[i] > 0) missed.push(t);
          rem[i] = k.wcet;
        }
      });
      const run = order.find((i) => rem[i] > 0);
      if (run === undefined) slots.push(-1);
      else {
        slots.push(run);
        rem[run]--;
      }
    }
    tasks.forEach((k, i) => {
      if (rem[i] > 0) missed.push(H);
    });
    return { slots, missed, H };
  }, [tasks]);
  const U = tasks.reduce((s, t) => s + t.wcet / t.period, 0);
  const n = tasks.length;
  const bound = n * (2 ** (1 / n) - 1);
  return (
    <LabFrame title="Will every task meet its deadline? (rate-monotonic)">
      <div className="controls" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 8 }}>
        {tasks.map((t, i) => (
          <div key={t.name}>
            <b style={{ color: t.color }}>{t.name}</b>
            <Slider label="Period (ticks)" value={t.period} min={2} max={20} step={1} onChange={(v) => set(i, "period", v)} />
            <Slider label="Work per run (ticks)" value={t.wcet} min={1} max={Math.max(1, t.period)} step={1} onChange={(v) => set(i, "wcet", v)} />
          </div>
        ))}
      </div>
      <svg viewBox={`0 0 ${sim.H * 14 + 10} ${n * 24 + 14}`} style={{ width: "100%", marginTop: 10 }}>
        {tasks.map((t, i) => (
          <g key={i}>
            <text x={2} y={i * 24 + 16} fontSize={9} fill="currentColor">{t.name.slice(0, 3)}</text>
            {sim.slots.map((s, x) => s === i && <rect key={x} x={x * 14 + 26 - 20} y={i * 24 + 4} width={13} height={16} rx={2} fill={t.color} />)}
            {range(Math.ceil(sim.H / t.period)).map((k) => <line key={k} x1={k * t.period * 14 + 6} x2={k * t.period * 14 + 6} y1={i * 24 + 1} y2={i * 24 + 23} stroke="currentColor" strokeOpacity={0.35} strokeDasharray="2 2" />)}
          </g>
        ))}
        {sim.missed.map((m, k) => <text key={k} x={m * 14 + 2} y={n * 24 + 10} fontSize={10} fill="#e76f51">✗</text>)}
      </svg>
      <div className="stats">
        <Stat label="CPU utilization" value={fmt(U * 100, 0) + "%"} tone={U > 1 ? "bad" : U <= bound ? "ok" : "warn"} />
        <Stat label="Guaranteed-safe limit" value={fmt(bound * 100, 0) + "%"} />
        <Stat label="Deadlines missed" value={sim.missed.length} tone={sim.missed.length ? "bad" : "ok"} />
      </div>
      <p className="muted small">Dashed lines mark each release. Shorter period means higher priority. Below the safe limit, deadlines are guaranteed; between it and 100% they may or may not be met, so simulate (as here); above 100% something must slip. Red ✗ shows a run that was not finished when the next one arrived.</p>
    </LabFrame>
  );
}

/* ================= Protocol overhead ================= */
export function ProtocolOverheadLab() {
  const [payload, setPayload] = useState(12);
  const [topic, setTopic] = useState(20);
  const [perHour, setPerHour] = useState(60);
  const [reuse, setReuse] = useState(false);
  const http = 330 + payload + (reuse ? 0 : 4200); // headers both ways, plus TCP+TLS setup when not reused
  const mqtt = 2 + 2 + topic + payload;
  const coap = 4 + 8 + payload + 2;
  const day = (b: number) => (b * perHour * 24) / 1024;
  return (
    <LabFrame title="What does one tiny reading cost on the wire?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Payload" value={payload} min={1} max={200} step={1} unit=" B" onChange={setPayload} />
          <Slider label="MQTT topic length" value={topic} min={5} max={80} step={1} unit=" B" onChange={setTopic} />
          <Slider label="Readings per hour" value={perHour} min={1} max={3600} step={1} onChange={setPerHour} />
          <Toggle label="HTTPS keeps its connection open" value={reuse} onChange={setReuse} />
        </div>
        <div>
          <Bars
            items={[
              { label: "HTTPS POST (bytes per reading)", value: http, color: "var(--c-loss)" },
              { label: "MQTT publish, open session", value: mqtt, color: "var(--c-data)" },
              { label: "CoAP over UDP", value: coap, color: "var(--c-model)" },
            ]}
            digits={0}
          />
          <div className="stats">
            <Stat label="HTTPS per day" value={fmt(day(http), 0) + " KB"} tone="bad" />
            <Stat label="MQTT per day" value={fmt(day(mqtt), 1) + " KB"} tone="ok" />
            <Stat label="Payload share, HTTPS" value={fmt((payload / http) * 100, 1) + "%"} />
          </div>
          <p className="muted small">Typical figures, not exact: HTTP headers run a few hundred bytes each way, and a fresh TLS connection adds several kilobytes of handshake. MQTT and CoAP headers are a few bytes, which matters on battery, cellular and LoRa links.</p>
        </div>
      </div>
    </LabFrame>
  );
}
