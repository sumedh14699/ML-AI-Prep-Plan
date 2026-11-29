import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean } from "../../lib/rng";
import { LineChart } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat, Toggle } from "../ui/Controls";

/* ================= ADC resolution and PWM averaging ================= */
export function ADCPWMLab() {
  const [bits, setBits] = useState(4);
  const [amp, setAmp] = useState(1.4);
  const [duty, setDuty] = useState(0.35);
  const vref = 3.3;
  const levels = 2 ** bits;
  const lsb = vref / levels;
  const f = 2;
  const n = 240;
  const analog = linspace(0, 1, n).map((t) => 1.65 + amp * Math.sin(2 * Math.PI * f * t));
  const digital = analog.map((v) => Math.min(levels - 1, Math.max(0, Math.floor(v / lsb))) * lsb + lsb / 2);
  const err = analog.map((v, i) => v - digital[i]);
  const rms = Math.sqrt(mean(err.map((e) => e * e)));
  const sigRms = amp / Math.SQRT2;
  const snr = 20 * Math.log10(sigRms / Math.max(rms, 1e-9));
  const pwm = linspace(0, 4, 400).map((t) => [t, t % 1 < duty ? vref : 0] as [number, number]);
  return (
    <LabFrame title="From volts to numbers and back: ADC bits and PWM duty">
      <div className="labgrid">
        <div className="controls">
          <Slider label="ADC resolution (bits)" value={bits} min={1} max={12} step={1} onChange={setBits} />
          <Slider label="Signal amplitude" value={amp} min={0.1} max={1.65} step={0.05} unit=" V" onChange={setAmp} />
          <Slider label="PWM duty cycle" value={duty} min={0} max={1} step={0.05} onChange={setDuty} />
        </div>
        <div>
          <LineChart
            height={190}
            xLabel="time (s)"
            yLabel="volts"
            series={[
              { name: "analog signal", pts: linspace(0, 1, n).map((t, i) => [t, analog[i]] as [number, number]), color: "var(--c-model)" },
              { name: `ADC (${bits} bit)`, pts: linspace(0, 1, n).map((t, i) => [t, digital[i]] as [number, number]), color: "var(--c-loss)" },
            ]}
          />
          <div className="stats">
            <Stat label="Levels" value={levels} />
            <Stat label="One step (LSB)" value={fmt(lsb * 1000, lsb < 0.01 ? 2 : 0) + " mV"} />
            <Stat label="Signal-to-noise" value={fmt(snr, 0) + " dB"} tone={snr > 40 ? "ok" : snr < 20 ? "bad" : "warn"} />
            <Stat label="Average of PWM" value={fmt(vref * duty, 2) + " V"} />
          </div>
          <LineChart height={110} xLabel="time (ms)" yLabel="pin V" yDomain={[-0.3, 3.6]} series={[{ name: "PWM pin", pts: pwm, color: "var(--c-data)" }]} hLines={[{ y: vref * duty, label: "average", color: "var(--muted)" }]} />
          <p className="muted small">Each extra bit halves the step and adds about 6 dB. A PWM pin only ever outputs 0 or 3.3 V; an LED or an RC filter averages it, so the duty cycle becomes an analog level.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Aliasing: sample too slowly and a different frequency appears ================= */
export function AliasLab() {
  const [f, setF] = useState(9);
  const [fs, setFs] = useState(40);
  const nyq = fs / 2;
  const alias = Math.abs(f - Math.round(f / fs) * fs);
  const ok = f < nyq;
  const cont = linspace(0, 1, 600).map((t) => [t, Math.sin(2 * Math.PI * f * t)] as [number, number]);
  const samples = range(Math.floor(fs) + 1).map((i) => [i / fs, Math.sin(2 * Math.PI * f * (i / fs))] as [number, number]);
  return (
    <LabFrame title="Sample rate vs signal frequency (Nyquist)">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Signal frequency" value={f} min={1} max={80} step={1} unit=" Hz" onChange={setF} />
          <Slider label="Sample rate" value={fs} min={4} max={120} step={1} unit=" Hz" onChange={setFs} />
        </div>
        <div>
          <LineChart
            height={210}
            xLabel="time (s)"
            series={[
              { name: "real signal", pts: cont, color: "var(--muted)" },
              { name: "what the samples show", pts: samples, color: "var(--c-loss)", dots: true },
            ]}
          />
          <div className="stats">
            <Stat label="Nyquist limit" value={fmt(nyq, 1) + " Hz"} />
            <Stat label="You will see" value={fmt(ok ? f : alias, 0) + " Hz"} tone={ok ? "ok" : "bad"} />
            <Stat label="Verdict" value={ok ? "Safe" : "Aliased!"} tone={ok ? "ok" : "bad"} />
          </div>
          <p className="muted small">Above half the sample rate the dots trace a slower wave that was never there, and no later processing can tell the difference. That is why sensors get an analog low-pass filter before the ADC.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= MQTT topic filters ================= */
const TOPICS = [
  "home/kitchen/temperature",
  "home/kitchen/humidity",
  "home/livingroom/temperature",
  "home/livingroom/lamp/status",
  "home/garage/door",
  "farm/greenhouse1/soil/moisture",
  "farm/greenhouse2/soil/moisture",
  "farm/greenhouse1/air/temperature",
  "$SYS/broker/uptime",
];
export function mqttMatch(filter: string, topic: string) {
  const f = filter.split("/"),
    t = topic.split("/");
  if (topic.startsWith("$") && (f[0] === "#" || f[0] === "+")) return false;
  for (let i = 0; i < f.length; i++) {
    if (f[i] === "#") return i === f.length - 1;
    if (i >= t.length) return false;
    if (f[i] !== "+" && f[i] !== t[i]) return false;
  }
  return f.length === t.length;
}
export function MqttTopicLab() {
  const [filter, setFilter] = useState("home/+/temperature");
  const presets = ["home/+/temperature", "home/#", "farm/+/soil/moisture", "+/+/temperature", "#", "home/kitchen"];
  const hits = TOPICS.filter((t) => mqttMatch(filter, t));
  return (
    <LabFrame title="Which topics does my subscription receive?">
      <div className="controls">
        <label className="slider">
          <span>Subscription filter</span>
          <input value={filter} onChange={(e) => setFilter(e.target.value)} spellCheck={false} style={{ fontFamily: "monospace", width: "100%" }} />
        </label>
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
          {presets.map((p) => (
            <button key={p} className="btn small" onClick={() => setFilter(p)}>{p}</button>
          ))}
        </div>
      </div>
      <ul className="mqttlist" style={{ listStyle: "none", padding: 0, margin: "10px 0" }}>
        {TOPICS.map((t) => {
          const m = mqttMatch(filter, t);
          return (
            <li key={t} style={{ fontFamily: "monospace", padding: "3px 8px", margin: "2px 0", borderRadius: 6, background: m ? "color-mix(in srgb, var(--ok, #2a9d8f) 22%, transparent)" : "transparent", opacity: m ? 1 : 0.5 }}>
              {m ? "✓ " : "· "}{t}
            </li>
          );
        })}
      </ul>
      <div className="stats">
        <Stat label="Matches" value={`${hits.length} of ${TOPICS.length}`} tone={hits.length ? "ok" : "warn"} />
      </div>
      <p className="muted small"><code>+</code> replaces exactly one level, <code>#</code> replaces everything below and must be last. A filter with no wildcard must match exactly. Topics starting with <code>$</code> are broker internals and are not matched by a leading wildcard.</p>
    </LabFrame>
  );
}

/* ================= Chunking for RAG ================= */
const DOC =
  "The pump controller runs on an ESP32. It reads soil moisture every ten minutes. When moisture drops below 30 percent it opens the valve. The valve stays open for at most twenty seconds. After watering there is a cooldown of one hour. During cooldown the pump never starts, even if the soil is dry. The cooldown protects the roots from flooding. Logs are sent over MQTT to the gateway. The gateway stores them in a SQLite database. Operators can change the moisture threshold from the dashboard. Changes take effect at the next reading. A manual override button stops the pump immediately.";
export function ChunkLab() {
  const words = useMemo(() => DOC.split(" "), []);
  const [size, setSize] = useState(24);
  const [overlap, setOverlap] = useState(0);
  const [fact, setFact] = useState("cooldown");
  const facts: Record<string, string> = {
    cooldown: "After watering there is a cooldown of one hour. During cooldown the pump never starts, even if the soil is dry.",
    valve: "When moisture drops below 30 percent it opens the valve. The valve stays open for at most twenty seconds.",
    logs: "Logs are sent over MQTT to the gateway. The gateway stores them in a SQLite database.",
  };
  const step = Math.max(1, size - overlap);
  const chunks: [number, number][] = [];
  for (let s = 0; s < words.length; s += step) {
    chunks.push([s, Math.min(words.length, s + size)]);
    if (s + size >= words.length) break;
  }
  const idx = DOC.indexOf(facts[fact]);
  const fs0 = DOC.slice(0, idx).split(" ").length - 1;
  const fe = fs0 + facts[fact].split(" ").length;
  const whole = chunks.findIndex(([a, b]) => a <= fs0 && b >= fe);
  const touching = chunks.filter(([a, b]) => b > fs0 && a < fe).length;
  const dup = (chunks.reduce((s, [a, b]) => s + (b - a), 0) / words.length - 1) * 100;
  return (
    <LabFrame title="Chunk size and overlap: does the answer survive the cut?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Chunk size (words)" value={size} min={8} max={60} step={1} onChange={(v) => { setSize(v); setOverlap((o) => Math.min(o, v - 1)); }} />
          <Slider label="Overlap (words)" value={overlap} min={0} max={Math.max(0, size - 1)} step={1} onChange={setOverlap} />
          <Select label="Fact the user asks about" value={fact} options={Object.keys(facts)} onChange={setFact} />
        </div>
        <div>
          <div style={{ lineHeight: 2, fontSize: 13 }}>
            {words.map((w, i) => {
              const inFact = i >= fs0 && i < fe;
              const starts = chunks.some(([a]) => a === i);
              return (
                <span key={i}>
                  {starts && <span style={{ borderLeft: "3px solid var(--c-loss)", marginRight: 3 }} />}
                  <span style={{ background: inFact ? "color-mix(in srgb, var(--c-data) 30%, transparent)" : "transparent", padding: "1px 1px" }}>{w} </span>
                </span>
              );
            })}
          </div>
          <div className="stats">
            <Stat label="Chunks" value={chunks.length} />
            <Stat label="Chunks touching the fact" value={touching} tone={touching === 1 ? "ok" : "warn"} />
            <Stat label="Whole fact in one chunk" value={whole >= 0 ? `yes (#${whole + 1})` : "NO, it is split"} tone={whole >= 0 ? "ok" : "bad"} />
            <Stat label="Extra storage from overlap" value={"+" + fmt(Math.max(0, dup), 0) + "%"} />
          </div>
          <p className="muted small">Red bars are chunk starts, blue is the fact. If no chunk holds the whole fact, retrieval can only return a half-answer. Overlap rescues split facts at the price of storing text twice; huge chunks keep facts whole but dilute the match with unrelated text.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Weight quantization error ================= */
function quant(w: number[], bits: number, group: number) {
  const qmax = 2 ** (bits - 1) - 1;
  const out = new Array<number>(w.length);
  for (let s = 0; s < w.length; s += group) {
    const g = w.slice(s, s + group);
    const sc = Math.max(...g.map(Math.abs)) / qmax || 1;
    g.forEach((v, i) => (out[s + i] = Math.max(-qmax, Math.min(qmax, Math.round(v / sc))) * sc));
  }
  return out;
}
const snrDb = (w: number[], q: number[]) => {
  const sig = mean(w.map((v) => v * v)),
    noise = mean(w.map((v, i) => (v - q[i]) ** 2));
  return 10 * Math.log10(sig / Math.max(noise, 1e-12));
};
export function QuantWeightsLab() {
  const [bits, setBits] = useState(4);
  const [outliers, setOutliers] = useState(true);
  const [group, setGroup] = useState(64);
  const w = useMemo(() => {
    const r = rng(7);
    const a = range(4096).map(() => gauss(r) * 0.05);
    if (outliers) [100, 900, 2000, 3100].forEach((i, k) => (a[i] = (k % 2 ? -1 : 1) * 0.6));
    return a;
  }, [outliers]);
  const curve = (g: number) => range(7).map((i) => [i + 2, snrDb(w, quant(w, i + 2, g))] as [number, number]);
  const qt = quant(w, bits, group);
  const snr = snrDb(w, qt);
  const snrTensor = snrDb(w, quant(w, bits, w.length));
  return (
    <LabFrame title="Weight quantization: bits, groups and outliers">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Bits per weight" value={bits} min={2} max={8} step={1} onChange={setBits} />
          <Select label="Scale shared by" value={String(group)} options={["16", "64", "256", String(w.length)]} onChange={(v) => setGroup(+v)} />
          <Toggle label="A few huge outlier weights" value={outliers} onChange={setOutliers} />
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="bits"
            yLabel="SNR (dB)"
            series={[
              { name: `group of ${group}`, pts: curve(group), color: "var(--c-model)" },
              { name: "one scale for all", pts: curve(w.length), color: "var(--c-loss)", dashed: true },
            ]}
            vLines={[{ x: bits, label: "now" }]}
          />
          <div className="stats">
            <Stat label="SNR with this group size" value={fmt(snr, 1) + " dB"} tone={snr > 25 ? "ok" : snr < 12 ? "bad" : "warn"} />
            <Stat label="SNR with one global scale" value={fmt(snrTensor, 1) + " dB"} tone={snrTensor > 25 ? "ok" : snrTensor < 12 ? "bad" : "warn"} />
            <Stat label="Size vs fp16" value={fmt(bits / 16 * 100, 0) + "%"} />
          </div>
          <p className="muted small">A single outlier stretches the scale, so every ordinary weight gets squeezed into a few levels. Sharing a scale across small groups confines the damage; that is why 4-bit formats store a scale per 32 to 128 weights.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Decision threshold from costs ================= */
export function CostThresholdLab() {
  const [fnCost, setFn] = useState(20);
  const [fpCost, setFp] = useState(1);
  const [prev, setPrev] = useState(0.1);
  const [sep, setSep] = useState(2);
  const N = 2000;
  const data = useMemo(() => {
    const r = rng(11);
    return range(N).map((i) => ({ y: i < N * prev ? 1 : 0, s: 0 })).map((d) => ({ y: d.y, z: gauss(r) }));
  }, [prev]);
  const score = (d: { y: number; z: number }) => d.z + (d.y ? sep : 0);
  const ths = linspace(-3, sep + 3, 60);
  const costs = ths.map((t) => {
    let fn = 0,
      fp = 0;
    data.forEach((d) => {
      const pred = score(d) > t;
      if (d.y && !pred) fn++;
      if (!d.y && pred) fp++;
    });
    return { t, fn, fp, c: fn * fnCost + fp * fpCost };
  });
  const best = costs.reduce((a, b) => (b.c < a.c ? b : a));
  const [t, setT] = useState(1);
  const cur = costs.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
  return (
    <LabFrame title="Pick the alert threshold that minimises real cost">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Cost of a missed fault" value={fnCost} min={1} max={100} step={1} onChange={setFn} />
          <Slider label="Cost of a false alarm" value={fpCost} min={1} max={20} step={1} onChange={setFp} />
          <Slider label="Faults in the data" value={prev} min={0.01} max={0.5} step={0.01} onChange={setPrev} />
          <Slider label="How separable the faults are" value={sep} min={0.5} max={4} step={0.1} onChange={setSep} />
          <Slider label="Your threshold" value={t} min={-3} max={sep + 3} step={0.1} onChange={setT} />
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="threshold"
            yLabel="total cost"
            series={[{ name: "total cost", pts: costs.map((c) => [c.t, c.c] as [number, number]), color: "var(--c-loss)" }]}
            vLines={[{ x: cur.t, label: "yours" }, { x: best.t, label: "best", color: "var(--c-data)" }]}
          />
          <div className="stats">
            <Stat label="Missed faults / false alarms (yours)" value={`${cur.fn} / ${cur.fp}`} />
            <Stat label="Your cost" value={cur.c} tone={cur.c <= best.c * 1.1 ? "ok" : "warn"} />
            <Stat label="Best cost" value={best.c} tone="ok" />
          </div>
          <p className="muted small">When a miss costs far more than a false alarm, the best threshold slides low (alert early). When faults are rare, even a good detector floods you with false alarms, so the optimum depends on all four sliders at once, not on accuracy.</p>
        </div>
      </div>
    </LabFrame>
  );
}
