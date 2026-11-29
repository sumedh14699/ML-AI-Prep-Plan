import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= Floating-point formats ================= */
function roundFloat(x: number, expBits: number, manBits: number) {
  if (x === 0 || !isFinite(x)) return x;
  const bias = 2 ** (expBits - 1) - 1;
  const maxExp = bias,
    minExp = 1 - bias;
  const ax = Math.abs(x);
  const ex = Math.floor(Math.log2(ax));
  let q: number;
  if (ex < minExp) q = 2 ** (minExp - manBits);
  else q = 2 ** (Math.min(ex, maxExp + 1) - manBits);
  let r = Math.round(ax / q) * q;
  if (r >= 2 ** (maxExp + 1)) return x > 0 ? Infinity : -Infinity;
  return x < 0 ? -r : r;
}
const FORMATS: [string, number, number][] = [
  ["float32", 8, 23],
  ["bfloat16", 8, 7],
  ["float16", 5, 10],
];
export function PrecisionLab() {
  const [e, setE] = useState(0.3);
  const [small, setSmall] = useState(-3);
  const x = 10 ** e * Math.PI;
  return (
    <LabFrame title="What do float16, bfloat16 and float32 actually store?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Value = π × 10^e, e =" value={e} min={-9} max={6} step={0.1} onChange={setE} />
          <Slider label="Tiny addend: 1 + 10^k, k =" value={small} min={-8} max={0} step={0.1} onChange={setSmall} />
        </div>
        <div>
          <table className="datatable" style={{ width: "100%", fontFamily: "monospace", fontSize: 13 }}>
            <thead>
              <tr><th align="left">format</th><th align="left">stores π × 10^e as</th><th align="left">relative error</th></tr>
            </thead>
            <tbody>
              {FORMATS.map(([n, eb, mb]) => {
                const r = roundFloat(x, eb, mb);
                const err = isFinite(r) ? Math.abs(r - x) / x : Infinity;
                return (
                  <tr key={n}>
                    <td>{n}</td>
                    <td>{isFinite(r) ? (r === 0 ? "0 (underflow)" : r.toPrecision(7)) : "∞ (overflow)"}</td>
                    <td style={{ color: err > 1e-2 ? "#e76f51" : undefined }}>{isFinite(err) ? err.toExponential(1) : "total loss"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <h4 style={{ margin: "14px 0 4px" }}>What is 1 + 10^{fmt(small, 1)} in each format?</h4>
          <div className="stats">
            {FORMATS.map(([n, eb, mb]) => {
              const v = roundFloat(1 + 10 ** small, eb, mb);
              return <Stat key={n} label={n} value={v === 1 ? "1 (addend lost)" : v.toPrecision(8)} tone={v === 1 ? "bad" : "ok"} />;
            })}
          </div>
          <p className="muted small">float16 has 10 mantissa bits (about 3 digits) but a narrow exponent: it overflows above 65,504 and underflows below ~6e-8. bfloat16 keeps float32's range with only 7 mantissa bits (about 2 digits). That is why fp16 training needs loss scaling and bf16 mostly does not, and why accumulations are kept in float32.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Diagnose the loss curve ================= */
const SCENARIOS: Record<string, { fix: string; why: string }> = {
  healthy: { why: "Both curves fall and settle close together.", fix: "Nothing to fix. Stop when validation flattens." },
  "learning rate too high": { why: "Training loss jumps around or blows up; it never settles.", fix: "Cut the learning rate 3 to 10×, add warm-up, clip gradients." },
  "learning rate too low": { why: "Steady but painfully slow descent; still falling at the end.", fix: "Raise the learning rate or use a schedule; check you are not at a plateau by design." },
  overfitting: { why: "Training keeps falling while validation turns upward.", fix: "More data or augmentation, regularization, smaller model, early stopping." },
  underfitting: { why: "Both losses plateau high and close together.", fix: "A bigger model, better features, train longer, lower regularization." },
  "bug (stuck at ln 2)": { why: "Loss sits at 0.693 = ln 2: the model predicts 50/50 whatever the input.", fix: "Check labels line up with inputs, the loss and activation pair, frozen layers, and that the data is not shuffled apart." },
  "validation leak": { why: "Validation is suspiciously better than training, then collapses in production.", fix: "Look for duplicates or future data across the split; split by group or time." },
};
function curve(kind: string, n = 60) {
  const r = rng(kind.length * 13);
  const noise = () => gauss(r);
  const tr: [number, number][] = [],
    va: [number, number][] = [];
  for (let t = 0; t < n; t++) {
    const u = t / (n - 1);
    let a = 0,
      b = 0;
    if (kind === "healthy") { a = 0.15 + 1.2 * Math.exp(-5 * u); b = a + 0.06 + 0.03 * u; }
    else if (kind === "learning rate too high") { a = 1.2 - 0.3 * u + 0.45 * Math.abs(Math.sin(t * 0.9)) + (u > 0.6 ? (u - 0.6) * 3 : 0); b = a + 0.15; }
    else if (kind === "learning rate too low") { a = 1.3 - 0.35 * u; b = a + 0.04; }
    else if (kind === "overfitting") { a = 0.05 + 1.2 * Math.exp(-6 * u); b = 0.45 + 0.9 * Math.exp(-6 * u) + 0.9 * Math.max(0, u - 0.3) ** 1.2; }
    else if (kind === "underfitting") { a = 0.85 + 0.5 * Math.exp(-8 * u); b = a + 0.03; }
    else if (kind === "bug (stuck at ln 2)") { a = 0.693 + 0.002 * noise(); b = 0.693 + 0.003 * noise(); }
    else { a = 0.5 + 0.9 * Math.exp(-5 * u); b = 0.2 + 0.3 * Math.exp(-5 * u); }
    tr.push([t, Math.max(0.01, a + 0.02 * noise())]);
    va.push([t, Math.max(0.01, b + 0.025 * noise())]);
  }
  return { tr, va };
}
export function CurveDiagnoseLab() {
  const names = Object.keys(SCENARIOS);
  const [kind, setKind] = useState("overfitting");
  const [hidden, setHidden] = useState(false);
  const [guess, setGuess] = useState("");
  const c = useMemo(() => curve(kind), [kind]);
  const pick = () => {
    const rest = names.filter((n) => n !== kind);
    setKind(rest[Math.floor(Math.random() * rest.length)]);
    setHidden(true);
    setGuess("");
  };
  return (
    <LabFrame title="Read the loss curves: what is wrong with this run?" actions={<button className="btn small" onClick={pick}>Random curve (test me)</button>}>
      <div className="labgrid">
        <div className="controls">
          {!hidden && <Select label="Scenario" value={kind} options={names} onChange={setKind} />}
          {hidden && (
            <>
              <Select label="Your diagnosis" value={guess || "choose…"} options={["choose…", ...names]} onChange={(v) => setGuess(v === "choose…" ? "" : v)} />
              <button className="btn small" onClick={() => setHidden(false)}>Reveal answer</button>
            </>
          )}
        </div>
        <div>
          <LineChart
            height={220}
            xLabel="epoch"
            yLabel="loss"
            series={[
              { name: "training", pts: c.tr, color: "var(--c-model)" },
              { name: "validation", pts: c.va, color: "var(--c-loss)" },
            ]}
          />
          {hidden ? (
            guess && <p>{guess === kind ? "✓ Correct. Reveal to see the reasoning and the fix." : "Not quite. Look again at the gap between the curves and their shape."}</p>
          ) : (
            <div className="stats">
              <Stat label="What you see" value={SCENARIOS[kind].why} />
              <Stat label="What to try" value={SCENARIOS[kind].fix} tone="ok" />
            </div>
          )}
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= IoU and non-maximum suppression ================= */
type Box = { x: number; y: number; w: number; h: number };
const iou = (a: Box, b: Box) => {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
};
export function IoUNmsLab() {
  const [dx, setDx] = useState(25);
  const [dy, setDy] = useState(15);
  const [scale, setScale] = useState(1);
  const [nms, setNms] = useState(0.5);
  const truth: Box = { x: 60, y: 40, w: 100, h: 80 };
  const pred: Box = { x: truth.x + dx, y: truth.y + dy, w: truth.w * scale, h: truth.h * scale };
  const v = iou(truth, pred);
  const dets = [
    { b: { x: 60, y: 40, w: 100, h: 80 }, s: 0.92 },
    { b: { x: 70, y: 46, w: 100, h: 80 }, s: 0.85 },
    { b: { x: 85, y: 55, w: 100, h: 80 }, s: 0.7 },
    { b: { x: 230, y: 50, w: 70, h: 90 }, s: 0.8 },
  ];
  const kept: number[] = [];
  [...dets.keys()].sort((a, b) => dets[b].s - dets[a].s).forEach((i) => {
    if (kept.every((k) => iou(dets[k].b, dets[i].b) < nms)) kept.push(i);
  });
  const rect = (b: Box, stroke: string, extra: object = {}) => <rect x={b.x} y={b.y} width={b.w} height={b.h} fill="none" stroke={stroke} strokeWidth={2} {...extra} />;
  return (
    <LabFrame title="IoU: how much do two boxes overlap, and which detections survive NMS?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Prediction shift x" value={dx} min={-80} max={80} step={1} onChange={setDx} />
          <Slider label="Prediction shift y" value={dy} min={-60} max={60} step={1} onChange={setDy} />
          <Slider label="Prediction size" value={scale} min={0.4} max={1.8} step={0.05} onChange={setScale} />
          <Slider label="NMS IoU threshold" value={nms} min={0.1} max={0.95} step={0.05} onChange={setNms} />
        </div>
        <div>
          <svg viewBox="0 0 320 170" style={{ width: "100%", maxWidth: 520 }}>
            {rect(truth, "#2a9d8f")}
            {rect(pred, "#e76f51", { strokeDasharray: "5 3" })}
            <text x={6} y={14} fontSize={11} fill="currentColor">green = ground truth, orange = prediction</text>
          </svg>
          <div className="stats">
            <Stat label="IoU" value={fmt(v, 2)} tone={v >= 0.5 ? "ok" : "bad"} />
            <Stat label="Counts as a hit at 0.5?" value={v >= 0.5 ? "yes" : "no"} tone={v >= 0.5 ? "ok" : "bad"} />
          </div>
          <svg viewBox="0 0 320 170" style={{ width: "100%", maxWidth: 520, marginTop: 8 }}>
            {dets.map((d, i) => (
              <g key={i} opacity={kept.includes(i) ? 1 : 0.35}>
                {rect(d.b, kept.includes(i) ? "#2f6fed" : "#999", { strokeDasharray: kept.includes(i) ? undefined : "4 3" })}
                <text x={d.b.x + 3} y={d.b.y + 13} fontSize={11} fill="currentColor">{d.s}</text>
              </g>
            ))}
          </svg>
          <div className="stats">
            <Stat label="Raw detections" value={dets.length} />
            <Stat label="Kept after NMS" value={kept.length} tone="ok" />
          </div>
          <p className="muted small">IoU = overlap area ÷ union area. NMS keeps the highest score and drops any box that overlaps it more than the threshold. Too low and it deletes neighbouring real objects (a crowd); too high and duplicates survive.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Servo and stepper arithmetic ================= */
export function ServoStepperLab() {
  const [pulse, setPulse] = useState(1500);
  const [spr, setSpr] = useState(200);
  const [micro, setMicro] = useState(16);
  const [rpm, setRpm] = useState(60);
  const [gear, setGear] = useState(1);
  const angle = ((pulse - 500) / 2000) * 180;
  const stepsPerSec = (rpm / 60) * spr * micro;
  const resolution = 360 / (spr * micro * gear);
  const rad = ((180 - angle) * Math.PI) / 180;
  return (
    <LabFrame title="Servo pulse width and stepper step rate">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Servo pulse width" value={pulse} min={500} max={2500} step={10} unit=" µs" onChange={setPulse} />
          <Select label="Steps per revolution" value={String(spr)} options={["200", "400"]} onChange={(v) => setSpr(+v)} />
          <Select label="Microstepping" value={String(micro)} options={["1", "2", "4", "8", "16", "32"]} onChange={(v) => setMicro(+v)} />
          <Slider label="Stepper speed" value={rpm} min={1} max={600} step={1} unit=" rpm" onChange={setRpm} />
          <Slider label="Gear reduction (n:1)" value={gear} min={1} max={50} step={1} onChange={setGear} />
        </div>
        <div>
          <svg viewBox="0 0 220 120" style={{ width: "100%", maxWidth: 300 }}>
            <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="var(--muted, #999)" strokeWidth={3} />
            <line x1={110} y1={110} x2={110 + 80 * Math.cos(rad)} y2={110 - 80 * Math.sin(rad)} stroke="#e76f51" strokeWidth={5} strokeLinecap="round" />
            <circle cx={110} cy={110} r={6} fill="currentColor" />
          </svg>
          <div className="stats">
            <Stat label="Servo angle" value={fmt(angle, 0) + "°"} />
            <Stat label="Duty of the 50 Hz signal" value={fmt((pulse / 20000) * 100, 1) + "%"} />
            <Stat label="Step pulses needed" value={fmt(stepsPerSec, 0) + " /s"} tone={stepsPerSec > 20000 ? "bad" : "ok"} />
            <Stat label="Output resolution" value={fmt(resolution, 3) + "°/step"} />
          </div>
          <p className="muted small">A hobby servo reads the pulse width every 20 ms: roughly 1 ms is one end, 1.5 ms centre, 2 ms the other end (the range varies by model). A stepper moves one pulse per step, so speed is set by pulse rate; microstepping gives finer positions but lowers torque per microstep, and above about 20 kHz a simple MCU timer may struggle.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= How long does a bus take? ================= */
export function BusTimeLab() {
  const [bytes, setBytes] = useState(1024);
  const [baud, setBaud] = useState("115200");
  const [i2c, setI2c] = useState("400");
  const [spi, setSpi] = useState(8);
  const uart = ((bytes * 10) / +baud) * 1000;
  const i2cMs = ((((bytes + 1) * 9 + 2) / (+i2c * 1000)) * 1000);
  const spiMs = ((bytes * 8) / (spi * 1e6)) * 1000;
  const fps = (ms: number) => (ms > 0 ? 1000 / ms : Infinity);
  return (
    <LabFrame title="Same bytes, different buses: how long does the transfer take?" actions={<button className="btn small" onClick={() => setBytes(1024)}>OLED frame (1 KB)</button>}>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Bytes to send" value={bytes} min={1} max={4096} step={1} onChange={setBytes} />
          <Select label="UART baud" value={baud} options={["9600", "115200", "921600"]} onChange={setBaud} />
          <Select label="I2C clock (kHz)" value={i2c} options={["100", "400", "1000"]} onChange={setI2c} />
          <Slider label="SPI clock" value={spi} min={1} max={40} step={1} unit=" MHz" onChange={setSpi} />
        </div>
        <div>
          <Bars
            items={[
              { label: "UART (10 bits per byte)", value: uart, color: "var(--c-loss)" },
              { label: "I2C (9 clocks per byte + address)", value: i2cMs, color: "var(--c-data)" },
              { label: "SPI (8 clocks per byte)", value: spiMs, color: "var(--c-model)" },
            ]}
            unit=" ms"
            digits={2}
          />
          <div className="stats">
            <Stat label="Frames per second, UART" value={fmt(fps(uart), 1)} />
            <Stat label="I2C" value={fmt(fps(i2cMs), 1)} />
            <Stat label="SPI" value={fmt(fps(spiMs), 0)} tone="ok" />
          </div>
          <p className="muted small">I2C pays an acknowledge bit per byte and is limited by its pull-up rise time; UART pays start and stop bits; SPI has almost no overhead and runs 10 to 100 times faster, at the cost of one chip-select wire per device. For a full-frame display, bus speed decides your frame rate.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Context window budget ================= */
export function ContextBudgetLab() {
  const [win, setWin] = useState("4096");
  const [sys, setSys] = useState(300);
  const [chunks, setChunks] = useState(4);
  const [chunkTok, setChunkTok] = useState(350);
  const [turns, setTurns] = useState(6);
  const [turnTok, setTurnTok] = useState(220);
  const [reply, setReply] = useState(512);
  const [prefill, setPrefill] = useState(400);
  const W = +win;
  const parts = [
    { n: "system prompt", v: sys, c: "#2a9d8f" },
    { n: "retrieved chunks", v: chunks * chunkTok, c: "#2f6fed" },
    { n: "chat history", v: turns * turnTok, c: "#e9c46a" },
    { n: "reserved for the answer", v: reply, c: "#e76f51" },
  ];
  const used = parts.reduce((s, p) => s + p.v, 0);
  const over = used - W;
  const prompt = used - reply;
  return (
    <LabFrame title="Budget a context window: what fits, and what does it cost?">
      <div className="labgrid">
        <div className="controls">
          <Select label="Context window (tokens)" value={win} options={["2048", "4096", "8192", "16384", "32768"]} onChange={setWin} />
          <Slider label="System prompt" value={sys} min={0} max={2000} step={10} onChange={setSys} />
          <Slider label="Retrieved chunks" value={chunks} min={0} max={20} step={1} onChange={setChunks} />
          <Slider label="Tokens per chunk" value={chunkTok} min={50} max={1000} step={10} onChange={setChunkTok} />
          <Slider label="Past turns kept" value={turns} min={0} max={40} step={1} onChange={setTurns} />
          <Slider label="Tokens per turn" value={turnTok} min={20} max={800} step={10} onChange={setTurnTok} />
          <Slider label="Reserved for the answer" value={reply} min={64} max={2048} step={32} onChange={setReply} />
          <Slider label="Prefill speed of your machine" value={prefill} min={50} max={3000} step={50} unit=" tok/s" onChange={setPrefill} />
        </div>
        <div>
          <div style={{ display: "flex", height: 28, borderRadius: 6, overflow: "hidden", border: "1px solid var(--border, #ccc)" }}>
            {parts.map((p) => (
              <div key={p.n} title={`${p.n}: ${p.v}`} style={{ width: `${(p.v / Math.max(W, used)) * 100}%`, background: p.c }} />
            ))}
            {over < 0 && <div style={{ flex: 1 }} />}
          </div>
          <p className="muted small" style={{ margin: "4px 0" }}>{parts.map((p) => `${p.n} ${p.v}`).join(" · ")}</p>
          <div className="stats">
            <Stat label="Total vs window" value={`${used} / ${W}`} tone={over > 0 ? "bad" : used > W * 0.85 ? "warn" : "ok"} />
            <Stat label="Overflow" value={over > 0 ? `${over} tokens must go` : "fits"} tone={over > 0 ? "bad" : "ok"} />
            <Stat label="Wait before the first word" value={fmt(prompt / prefill, 1) + " s"} tone={prompt / prefill > 10 ? "bad" : "ok"} />
          </div>
          <p className="muted small">When the total exceeds the window, something is cut: usually the oldest history or the lowest-ranked chunks. A bigger window does not make the model use all of it well, and the prompt must be read before the first word appears, so long prompts feel slow on a laptop.</p>
        </div>
      </div>
    </LabFrame>
  );
}
