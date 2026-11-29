import { useMemo, useState, useEffect } from "react";
import { rng, gauss, fmt, linspace, range, mean, std, clamp } from "../../lib/rng";
import { LineChart } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, useLoop } from "../ui/Controls";

/* ================= Band gap / semiconductors ================= */
const MATS: Record<string, { gap: number; note: string }> = {
  "Copper (metal)": { gap: 0, note: "Bands overlap: free electrons everywhere, so it conducts at any temperature." },
  "Germanium": { gap: 0.67, note: "Small gap semiconductor; leaks current when warm." },
  "Silicon": { gap: 1.12, note: "The workhorse of electronics: transistors, diodes, solar cells." },
  "Gallium arsenide (IR LED)": { gap: 1.42, note: "Direct gap: electrons falling across it emit infrared light." },
  "Gallium phosphide (green LED)": { gap: 2.26, note: "Wider gap → higher-energy (greener) photons." },
  "Gallium nitride (blue LED)": { gap: 3.4, note: "Blue/violet LEDs; Nobel Prize 2014." },
  "Diamond (insulator)": { gap: 5.5, note: "Gap too wide for thermal energy to cross: an insulator." },
};
function nmToRGB(nm: number) {
  let r = 0,
    g = 0,
    b = 0;
  if (nm < 380 || nm > 780) return nm > 780 ? "rgb(90,0,0)" : "rgb(60,0,90)";
  if (nm < 440) [r, b] = [(440 - nm) / 60, 1];
  else if (nm < 490) [g, b] = [(nm - 440) / 50, 1];
  else if (nm < 510) [g, b] = [1, (510 - nm) / 20];
  else if (nm < 580) [r, g] = [(nm - 510) / 70, 1];
  else if (nm < 645) [r, g] = [1, (645 - nm) / 65];
  else r = 1;
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}
export function BandGapViz() {
  const [mat, setMat] = useState("Silicon");
  const [T, setT] = useState(300);
  const [dope, setDope] = useState<"pure" | "N-type (phosphorus)" | "P-type (boron)">("pure");
  const [bias, setBias] = useState(0);
  const { gap, note } = MATS[mat];
  const kT = 8.617e-5 * T;
  const intrinsic = gap === 0 ? 40 : clamp(Math.round(40 * Math.exp(-gap / (2 * kT)) * 1e4), 0, 40);
  const donors = dope === "N-type (phosphorus)" && gap > 0 ? 14 : 0;
  const acceptors = dope === "P-type (boron)" && gap > 0 ? 14 : 0;
  const electrons = intrinsic + donors,
    holes = intrinsic + acceptors;
  const r = rng(Math.round(T) + gap * 100 + donors + acceptors);
  const H = 220,
    gapPx = gap === 0 ? -20 : 20 + gap * 22;
  const vbTop = H / 2 + gapPx / 2,
    cbBot = H / 2 - gapPx / 2;
  const lambda = gap > 0 ? 1240 / gap : 0;
  const Is = 1e-12,
    Vt = kT;
  const I = Is * (Math.exp(Math.min(bias, 0.9) / Vt) - 1);
  return (
    <LabFrame title="Why some materials conduct: energy bands">
      <div className="labgrid">
        <svg viewBox={`0 0 260 ${H}`} className="bandsvg" aria-label="Band diagram">
          <rect x={20} y={10} width={220} height={cbBot - 10} fill="rgba(231,111,81,.18)" />
          <text x={26} y={24} className="tick">
            conduction band (electrons free to move)
          </text>
          <rect x={20} y={vbTop} width={220} height={H - 10 - vbTop} fill="rgba(47,111,237,.18)" />
          <text x={26} y={H - 16} className="tick">
            valence band (electrons bound to atoms)
          </text>
          {gap > 0 && (
            <>
              <line x1={130} x2={130} y1={cbBot} y2={vbTop} stroke="var(--muted)" markerEnd="url(#arr)" />
              <text x={136} y={H / 2 + 4} className="tick">
                gap {gap} eV
              </text>
            </>
          )}
          {range(electrons).map((i) => (
            <circle key={"e" + i} cx={28 + r() * 205} cy={14 + r() * Math.max(4, cbBot - 22)} r={3.5} fill="#e76f51" />
          ))}
          {range(holes).map((i) => (
            <circle key={"h" + i} cx={28 + r() * 205} cy={vbTop + 6 + r() * Math.max(4, H - 30 - vbTop)} r={3.5} fill="none" stroke="#2f6fed" strokeWidth={1.5} />
          ))}
          {donors > 0 && <line x1={20} x2={240} y1={cbBot + 6} y2={cbBot + 6} stroke="#e76f51" strokeDasharray="3 3" />}
          {acceptors > 0 && <line x1={20} x2={240} y1={vbTop - 6} y2={vbTop - 6} stroke="#2f6fed" strokeDasharray="3 3" />}
        </svg>
        <div className="controls">
          <Select label="Material" value={mat} options={Object.keys(MATS)} onChange={setMat} />
          <Slider label="Temperature" value={T} min={50} max={600} step={5} unit="K" onChange={setT} />
          <Seg value={dope} options={["pure", "N-type (phosphorus)", "P-type (boron)"] as const} onChange={setDope} />
          <div className="stats">
            <Stat label="Free electrons (dots)" value={electrons} />
            <Stat label="Holes (rings)" value={holes} />
            {lambda > 0 && <Stat label="Photon if electron drops" value={`${lambda.toFixed(0)} nm`} />}
          </div>
          {lambda > 0 && (
            <div className="row">
              <span className="ledswatch" style={{ background: nmToRGB(lambda) }} /> <small className="muted">{lambda > 780 ? "infrared (invisible)" : lambda < 380 ? "ultraviolet" : "visible light"}</small>
            </div>
          )}
          <p className="small">{note}</p>
          <p className="muted small">Doping adds a few impurity atoms. Phosphorus has one extra electron (N-type: negative carriers). Boron is one short, leaving a "hole" (P-type: positive carriers). Joining P and N makes a diode, the basis of LEDs and transistors.</p>
        </div>
      </div>
      <h5>PN junction (diode) at {T} K</h5>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Voltage across diode" value={bias} min={-2} max={0.9} step={0.01} unit="V" onChange={setBias} />
          <Stat label="Current" value={I < 1e-9 ? "≈ 0 (blocked)" : fmt(I * 1000, 3) + " mA"} tone={I > 0.03 ? "bad" : undefined} />
          <p className="muted small">Forward bias (+) shrinks the depletion zone and current rises exponentially after about 0.6 V for silicon. Reverse bias (−) widens it and blocks current. That one-way valve is a diode.</p>
        </div>
        <LineChart series={[{ name: "I (mA)", pts: linspace(-1, 0.85, 120).map((v) => [v, Math.min(60, Is * (Math.exp(v / Vt) - 1) * 1000)]) }]} vLines={[{ x: bias, label: "you" }]} xLabel="voltage (V)" yLabel="current (mA)" height={170} />
      </div>
    </LabFrame>
  );
}

/* ================= Circuits ================= */
type CMode = "Ohm's law" | "series" | "parallel" | "voltage divider" | "LED + resistor";
const LEDS: Record<string, { vf: number; color: string }> = { red: { vf: 2.0, color: "#ff3b30" }, green: { vf: 2.2, color: "#34c759" }, blue: { vf: 3.1, color: "#0a84ff" }, white: { vf: 3.2, color: "#f5f5f5" } };
export function CircuitLab({ mode: m0 = "Ohm's law" }: { mode?: CMode }) {
  const [mode, setMode] = useState<CMode>(m0);
  const [V, setV] = useState(5);
  const [R1, setR1] = useState(1000);
  const [R2, setR2] = useState(2200);
  const [led, setLed] = useState("red");
  let I = 0,
    readings: { label: string; value: string; tone?: "bad" | "warn" | "ok" }[] = [],
    warn = "";
  if (mode === "Ohm's law") {
    I = V / R1;
    readings = [
      { label: "Current I = V/R", value: fmt(I * 1000, 2) + " mA" },
      { label: "Power P = V·I", value: fmt(V * I * 1000, 1) + " mW", tone: V * I > 0.25 ? "bad" : undefined },
    ];
    if (V * I > 0.25) warn = "A common ¼ W resistor would overheat at this power.";
  } else if (mode === "series" || mode === "voltage divider") {
    I = V / (R1 + R2);
    readings = [
      { label: "Total resistance", value: fmt(R1 + R2, 0) + " Ω" },
      { label: "Current (same everywhere)", value: fmt(I * 1000, 3) + " mA" },
      { label: "Voltage across R1", value: fmt(I * R1, 3) + " V" },
      { label: mode === "voltage divider" ? "Vout (across R2)" : "Voltage across R2", value: fmt(I * R2, 3) + " V" },
    ];
  } else if (mode === "parallel") {
    const I1 = V / R1,
      I2 = V / R2;
    I = I1 + I2;
    readings = [
      { label: "Total resistance", value: fmt((R1 * R2) / (R1 + R2), 1) + " Ω" },
      { label: "Current through R1", value: fmt(I1 * 1000, 2) + " mA" },
      { label: "Current through R2", value: fmt(I2 * 1000, 2) + " mA" },
      { label: "Total current", value: fmt(I * 1000, 2) + " mA" },
    ];
  } else {
    const vf = LEDS[led].vf;
    I = V > vf ? (V - vf) / R1 : 0;
    readings = [
      { label: "LED forward voltage", value: vf + " V" },
      { label: "LED current", value: fmt(I * 1000, 1) + " mA", tone: I > 0.025 ? "bad" : I < 0.002 ? "warn" : "ok" },
      { label: "Ideal resistor for 15 mA", value: V > vf ? fmt((V - vf) / 0.015, 0) + " Ω" : "–" },
    ];
    if (I > 0.025) warn = "Over ~20–25 mA a typical LED burns out. Use a larger resistor.";
    if (V <= vf) warn = "Supply is below the LED's forward voltage: it stays dark.";
  }
  const speed = I > 0 ? clamp(0.4 / (I * 1000), 0.05, 6) : 0;
  const glow = mode === "LED + resistor" ? clamp(I / 0.02, 0, 1.3) : 0;
  const resistor = (x: number, y: number, label: string, vertical = false) => (
    <g transform={`translate(${x},${y})${vertical ? " rotate(90)" : ""}`}>
      <rect x={-26} y={-9} width={52} height={18} rx={3} fill="var(--card)" stroke="var(--fg)" strokeWidth={2} />
      <text x={0} y={vertical ? -14 : -14} textAnchor="middle" className="tick" transform={vertical ? "rotate(-90)" : undefined}>
        {label}
      </text>
    </g>
  );
  return (
    <LabFrame title="Circuit simulator">
      <Seg value={mode} options={["Ohm's law", "series", "parallel", "voltage divider", "LED + resistor"] as const} onChange={setMode} />
      <div className="labgrid">
        <svg viewBox="0 0 320 200" className="circsvg" aria-label="Circuit schematic">
          <path
            d={mode === "parallel" ? "M40 160 L40 40 L280 40 L280 160 Z" : "M40 160 L40 40 L280 40 L280 160 Z"}
            fill="none"
            stroke="var(--fg)"
            strokeWidth={2}
          />
          {I > 0 && (
            <path d="M40 160 L40 40 L280 40 L280 160 Z" fill="none" stroke="#c9a227" strokeWidth={3} strokeDasharray="4 14" className="flow" style={{ animationDuration: `${speed}s` }} />
          )}
          <g>
            <line x1={28} x2={52} y1={95} y2={95} stroke="var(--fg)" strokeWidth={3} />
            <line x1={33} x2={47} y1={105} y2={105} stroke="var(--fg)" strokeWidth={3} />
            <rect x={30} y={96} width={20} height={8} fill="var(--card)" />
            <text x={58} y={104} className="tick">
              {V} V
            </text>
          </g>
          {mode === "Ohm's law" && resistor(160, 40, `R = ${R1} Ω`)}
          {(mode === "series" || mode === "voltage divider") && (
            <>
              {resistor(120, 40, `R1 ${R1} Ω`)}
              {resistor(280, 100, `R2 ${R2} Ω`, true)}
              {mode === "voltage divider" && (
                <>
                  <circle cx={280} cy={40} r={4} fill="var(--c-model)" />
                  <line x1={280} y1={40} x2={310} y2={40} stroke="var(--c-model)" strokeWidth={2} />
                  <text x={292} y={32} className="tick">
                    Vout
                  </text>
                </>
              )}
            </>
          )}
          {mode === "parallel" && (
            <>
              <line x1={160} x2={160} y1={40} y2={160} stroke="var(--fg)" strokeWidth={2} />
              {resistor(160, 100, `R1 ${R1} Ω`, true)}
              {resistor(280, 100, `R2 ${R2} Ω`, true)}
            </>
          )}
          {mode === "LED + resistor" && (
            <>
              {resistor(120, 40, `R ${R1} Ω`)}
              <g transform="translate(280,100)">
                <circle r={16} fill={LEDS[led].color} opacity={0.15 + glow * 0.8} style={{ filter: glow > 0.05 ? `drop-shadow(0 0 ${6 + glow * 14}px ${LEDS[led].color})` : undefined }} />
                <polygon points="-9,-8 9,-8 0,8" fill="var(--fg)" />
                <line x1={-9} x2={9} y1={8} y2={8} stroke="var(--fg)" strokeWidth={2} />
              </g>
            </>
          )}
          <line x1={40} x2={280} y1={160} y2={160} stroke="var(--fg)" strokeWidth={2} />
        </svg>
        <div className="controls">
          <Slider label="Battery voltage" value={V} min={0} max={12} step={0.1} unit="V" onChange={setV} />
          <Slider label={mode === "LED + resistor" ? "Resistor" : "R1"} value={R1} min={10} max={100000} log unit="Ω" onChange={(v) => setR1(Math.round(v))} />
          {(mode === "series" || mode === "parallel" || mode === "voltage divider") && <Slider label="R2" value={R2} min={10} max={100000} log unit="Ω" onChange={(v) => setR2(Math.round(v))} />}
          {mode === "LED + resistor" && <Select label="LED colour" value={led} options={Object.keys(LEDS)} onChange={setLed} />}
          <div className="stats">
            {readings.map((r) => (
              <Stat key={r.label} label={r.label} value={r.value} tone={r.tone} />
            ))}
          </div>
          {warn && <p className="warnline">⚠ {warn}</p>}
          <p className="muted small">Yellow dashes show current flowing; faster = more current. {mode === "series" ? "In series, current is the same everywhere and voltages add up." : mode === "parallel" ? "In parallel, each branch sees the full voltage and currents add up." : mode === "voltage divider" ? "Vout = V · R2 / (R1 + R2). This is how analog sensors (thermistors, LDRs) turn resistance into a voltage a microcontroller can read." : "V = I · R: double the voltage, double the current; double the resistance, halve it."}</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Logic gates and adders ================= */
const G: Record<string, (a: number, b: number) => number> = {
  AND: (a, b) => a & b,
  OR: (a, b) => a | b,
  NAND: (a, b) => 1 - (a & b),
  NOR: (a, b) => 1 - (a | b),
  XOR: (a, b) => a ^ b,
  NOT: (a) => 1 - a,
};
export function LogicGateLab() {
  const [tab, setTab] = useState<"gates" | "half adder" | "4-bit adder">("gates");
  const [gate, setGate] = useState("AND");
  const [a, setA] = useState(0);
  const [b, setB] = useState(1);
  const [x, setX] = useState([0, 1, 1, 0]);
  const [y, setY] = useState([0, 1, 1, 1]);
  const Bit = ({ v, onClick, label }: { v: number; onClick?: () => void; label?: string }) => (
    <button className={"bit " + (v ? "on" : "")} onClick={onClick} aria-pressed={!!v}>
      {label && <small>{label}</small>}
      {v}
    </button>
  );
  const sum: number[] = [],
    carry: number[] = [];
  let c = 0;
  for (let i = 3; i >= 0; i--) {
    const s = x[i] ^ y[i] ^ c;
    const nc = (x[i] & y[i]) | (c & (x[i] ^ y[i]));
    sum[i] = s;
    carry[i] = nc;
    c = nc;
  }
  const toN = (bits: number[]) => bits.reduce((s, v) => s * 2 + v, 0);
  return (
    <LabFrame title="Digital logic: computing with on/off">
      <Seg value={tab} options={["gates", "half adder", "4-bit adder"] as const} onChange={setTab} />
      {tab === "gates" && (
        <div className="labgrid">
          <div>
            <Select label="Gate" value={gate} options={Object.keys(G)} onChange={setGate} />
            <div className="row gaterow">
              <Bit v={a} label="A" onClick={() => setA(1 - a)} />
              {gate !== "NOT" && <Bit v={b} label="B" onClick={() => setB(1 - b)} />}
              <span className="gatebox">{gate}</span>
              <span className={"led " + (G[gate](a, b) ? "lit" : "")} aria-label={`output ${G[gate](a, b)}`} />
            </div>
          </div>
          <table className="mini">
            <thead>
              <tr>
                <th>A</th>
                {gate !== "NOT" && <th>B</th>}
                <th>out</th>
              </tr>
            </thead>
            <tbody>
              {(gate === "NOT" ? [[0, 0], [1, 0]] : [[0, 0], [0, 1], [1, 0], [1, 1]]).map(([p, q]) => (
                <tr key={`${p}${q}`} className={p === a && (gate === "NOT" || q === b) ? "hlrow" : ""}>
                  <td>{p}</td>
                  {gate !== "NOT" && <td>{q}</td>}
                  <td>{G[gate](p, q)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Inside a chip each gate is a few transistors acting as switches. NAND alone can build every other gate, and therefore a whole computer.</p>
        </div>
      )}
      {tab === "half adder" && (
        <div>
          <div className="row gaterow">
            <Bit v={a} label="A" onClick={() => setA(1 - a)} />
            <Bit v={b} label="B" onClick={() => setB(1 - b)} />
            <span className="gatebox">XOR → sum</span>
            <Bit v={a ^ b} label="S" />
            <span className="gatebox">AND → carry</span>
            <Bit v={a & b} label="C" />
          </div>
          <p className="small">
            {a} + {b} = {a + b} = binary <b>{(a & b) ? "1" : ""}{a ^ b}</b>. Two gates add two bits: XOR gives the sum digit, AND gives the carry.
          </p>
        </div>
      )}
      {tab === "4-bit adder" && (
        <div>
          <div className="row">
            <span className="muted">A =</span>
            {x.map((v, i) => (
              <Bit key={i} v={v} onClick={() => setX(x.map((q, j) => (j === i ? 1 - q : q)))} />
            ))}
            <span>= {toN(x)}</span>
          </div>
          <div className="row">
            <span className="muted">B =</span>
            {y.map((v, i) => (
              <Bit key={i} v={v} onClick={() => setY(y.map((q, j) => (j === i ? 1 - q : q)))} />
            ))}
            <span>= {toN(y)}</span>
          </div>
          <div className="row">
            <span className="muted">carry</span>
            {carry.map((v, i) => (
              <span key={i} className={"carry " + (v ? "on" : "")}>
                {v}
              </span>
            ))}
          </div>
          <div className="row">
            <span className="muted">sum =</span>
            <Bit v={c} label="overflow" />
            {sum.map((v, i) => (
              <Bit key={i} v={v} />
            ))}
            <b>= {toN([c, ...sum])}</b>
          </div>
          <p className="muted small">Four full adders chained: each passes its carry to the next (a ripple-carry adder). Click bits to change the numbers. The same idea, scaled to 64 bits and billions of transistors, is your CPU's arithmetic unit.</p>
        </div>
      )}
    </LabFrame>
  );
}

/* ================= ADC: sampling and quantization ================= */
export function ADCLab() {
  const [f, setF] = useState(2);
  const [fs, setFs] = useState(20);
  const [bits, setBits] = useState(4);
  const [vref, setVref] = useState(3.3);
  const T = 2;
  const sig = (t: number) => vref / 2 + (vref / 2.2) * Math.sin(2 * Math.PI * f * t);
  const levels = 2 ** bits;
  const q = (v: number) => (Math.round((clamp(v, 0, vref) / vref) * (levels - 1)) / (levels - 1)) * vref;
  const ts = range(Math.floor(T * fs) + 1).map((i) => i / fs);
  const alias = Math.abs(f - fs * Math.round(f / fs));
  const stair: [number, number][] = ts.flatMap((t, i) => [[t, q(sig(t))], [ts[i + 1] ?? T, q(sig(t))]] as [number, number][]);
  return (
    <LabFrame title="Analog to digital: sampling and quantization">
      <LineChart
        series={[
          { name: "analog signal", pts: linspace(0, T, 400).map((t) => [t, sig(t)]), color: "var(--muted)" },
          { name: "digital value held", pts: stair, color: "var(--c-model)" },
          { name: "samples", pts: ts.map((t) => [t, q(sig(t))]), dots: true, color: "var(--c-model)" },
          ...(fs < 2 * f ? [{ name: `what you think you saw (${alias.toFixed(2)} Hz)`, pts: linspace(0, T, 300).map((t) => [t, vref / 2 + (vref / 2.2) * Math.sin(2 * Math.PI * alias * t * (f > fs / 2 ? -1 : 1))] as [number, number]), color: "var(--c-loss)", dashed: true }] : []),
        ]}
        xLabel="time (s)"
        yLabel="voltage (V)"
        yDomain={[0, vref]}
        height={240}
      />
      <div className="labgrid">
        <div className="controls">
          <Slider label="Signal frequency" value={f} min={0.2} max={20} step={0.1} unit="Hz" onChange={setF} />
          <Slider label="Sample rate" value={fs} min={1} max={100} step={1} unit="Hz" onChange={setFs} />
          <Slider label="ADC resolution" value={bits} min={1} max={12} step={1} unit="bits" onChange={setBits} />
          <Slider label="Reference voltage" value={vref} min={1} max={5} step={0.1} unit="V" onChange={setVref} />
        </div>
        <div>
          <div className="stats">
            <Stat label="Levels" value={levels} />
            <Stat label="Step size" value={fmt((vref / (levels - 1)) * 1000, 1) + " mV"} />
            <Stat label="Nyquist limit" value={fs / 2 + " Hz"} tone={fs < 2 * f ? "bad" : "ok"} />
          </div>
          {fs < 2 * f && <p className="warnline">Aliasing: you sample slower than twice the signal frequency, so the samples trace a slower fake wave. Sample faster or filter the signal first.</p>}
          <p className="muted small">An ESP32 ADC has 12 bits (4096 levels) and reads 0–3.3 V, so each step is about 0.8 mV. Code reading: raw = round(V / Vref × (2^bits − 1)).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= PWM ================= */
export function PWMLab() {
  const [duty, setDuty] = useState(0.3);
  const [freq, setFreq] = useState(500);
  const [mode, setMode] = useState<"LED brightness" | "servo angle" | "motor speed">("LED brightness");
  const [blink, setBlink] = useState(true);
  useEffect(() => {
    if (freq >= 60) return;
    const t = setInterval(() => setBlink((b) => !b), 1000 / freq / 2);
    return () => clearInterval(t);
  }, [freq]);
  const vcc = 3.3;
  const per = 1 / freq;
  const pulseMs = duty * 20;
  const angle = clamp(((pulseMs - 0.5) / 2) * 180, 0, 180);
  const effFreq = mode === "servo angle" ? 50 : freq;
  const wave: [number, number][] = [];
  for (let k = 0; k < 4; k++) {
    const t0 = (k * 1) / effFreq;
    wave.push([t0 * 1000, 0], [t0 * 1000, vcc], [(t0 + duty / effFreq) * 1000, vcc], [(t0 + duty / effFreq) * 1000, 0], [((k + 1) / effFreq) * 1000, 0]);
  }
  return (
    <LabFrame title="PWM: faking an analog output with fast on/off">
      <Seg value={mode} options={["LED brightness", "servo angle", "motor speed"] as const} onChange={setMode} />
      <LineChart series={[{ name: "pin voltage", pts: wave }]} hLines={[{ y: duty * vcc, label: `average ${fmt(duty * vcc)} V` }]} xLabel="time (ms)" yLabel="V" yDomain={[0, 3.6]} height={170} />
      <div className="labgrid">
        <div className="controls">
          <Slider label="Duty cycle" value={duty} min={0} max={1} step={0.005} onChange={setDuty} />
          {mode !== "servo angle" && <Slider label="Frequency" value={freq} min={2} max={20000} log unit="Hz" onChange={setFreq} />}
          <Stat label="Average voltage" value={fmt(duty * vcc) + " V"} />
          {mode === "servo angle" && <Stat label="Pulse width (50 Hz)" value={fmt(pulseMs) + " ms"} tone={pulseMs < 0.5 || pulseMs > 2.5 ? "warn" : undefined} />}
          <p className="muted small">duty_u16 = {Math.round(duty * 65535)} in MicroPython (0–65535). Period = {fmt(per * 1000, 3)} ms.</p>
        </div>
        <div className="pwmvis">
          {mode === "LED brightness" && (
            <>
              <span className="ledbig" style={{ opacity: freq < 60 ? (blink ? 1 : 0.05) : 0.05 + duty * 0.95, boxShadow: `0 0 ${duty * 40}px #ff3b30` }} />
              <p className="small">{freq < 60 ? "Below ~60 Hz your eye sees flicker." : "Fast enough that your eye averages it into steady brightness."}</p>
            </>
          )}
          {mode === "servo angle" && (
            <svg viewBox="-60 -60 120 70" width={200} aria-label="Servo arm">
              <path d="M -50 0 A 50 50 0 0 1 50 0" fill="none" stroke="var(--line)" strokeWidth={4} />
              <line x1={0} y1={0} x2={-45 * Math.cos((angle * Math.PI) / 180)} y2={-45 * Math.sin((angle * Math.PI) / 180)} stroke="var(--c-model)" strokeWidth={6} strokeLinecap="round" />
              <circle r={6} fill="var(--fg)" />
              <text x={0} y={-50} textAnchor="middle" className="tick">
                {angle.toFixed(0)}°
              </text>
            </svg>
          )}
          {mode === "motor speed" && (
            <>
              <div className="motor" style={{ animationDuration: duty > 0.05 ? `${0.25 / duty}s` : "0s", animationPlayState: duty > 0.05 ? "running" : "paused" }} />
              <p className="small">Motors need a driver (transistor or H-bridge); a GPIO pin can only supply a few milliamps.</p>
            </>
          )}
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Resistor colour code ================= */
const COLORS = ["black", "brown", "red", "orange", "yellow", "green", "blue", "violet", "grey", "white"];
const CSS_COL = ["#111", "#7b3f00", "#d00", "#f80", "#fd0", "#080", "#00c", "#80c", "#888", "#fff"];
export function ResistorColorLab() {
  const [b1, setB1] = useState(2);
  const [b2, setB2] = useState(2);
  const [mult, setMult] = useState(2);
  const [tol, setTol] = useState<"gold ±5%" | "silver ±10%" | "brown ±1%">("gold ±5%");
  const [target, setTarget] = useState("4700");
  const value = (b1 * 10 + b2) * 10 ** mult;
  const pretty = (v: number) => (v >= 1e6 ? v / 1e6 + " MΩ" : v >= 1e3 ? v / 1e3 + " kΩ" : v + " Ω");
  const t = Math.round(Number(target));
  const exp = t >= 10 ? Math.floor(Math.log10(t)) - 1 : 0;
  const digits = t >= 10 ? Math.round(t / 10 ** exp) : t;
  const tolCol = tol.startsWith("gold") ? "#c9a227" : tol.startsWith("silver") ? "#bbb" : "#7b3f00";
  return (
    <LabFrame title="Reading resistor colour bands">
      <svg viewBox="0 0 300 70" className="ressvg" aria-label="Resistor">
        <line x1={0} x2={300} y1={35} y2={35} stroke="#999" strokeWidth={4} />
        <rect x={70} y={12} width={160} height={46} rx={18} fill="#e7cfa0" stroke="#a88" />
        {[b1, b2, mult].map((c, i) => (
          <rect key={i} x={95 + i * 28} y={12} width={12} height={46} fill={CSS_COL[c]} />
        ))}
        <rect x={198} y={12} width={12} height={46} fill={tolCol} />
      </svg>
      <div className="labgrid">
        <div className="controls">
          {[
            ["1st digit", b1, setB1],
            ["2nd digit", b2, setB2],
            ["multiplier (×10^n)", mult, setMult],
          ].map(([l, v, s]) => (
            <Select key={l as string} label={l as string} value={COLORS[v as number]} options={COLORS} onChange={(c) => (s as (n: number) => void)(COLORS.indexOf(c))} />
          ))}
          <Select label="tolerance" value={tol} options={["gold ±5%", "silver ±10%", "brown ±1%"] as const} onChange={setTol} />
          <Stat label="Value" value={`${pretty(value)} ${tol.split(" ")[1]}`} />
        </div>
        <div className="controls">
          <label className="select">
            <span>Find bands for a value (Ω)</span>
            <input value={target} onChange={(e) => setTarget(e.target.value)} />
          </label>
          {t >= 10 && digits < 100 ? (
            <p>
              {COLORS[Math.floor(digits / 10)]} – {COLORS[digits % 10]} – {COLORS[exp] ?? "?"} – gold
            </p>
          ) : (
            <p className="muted">Enter a value of 10 Ω or more.</p>
          )}
          <button onClick={() => { setB1(Math.floor(digits / 10)); setB2(digits % 10); setMult(exp); }}>Show on resistor</button>
          <p className="muted small">Memory aid for 0–9: black, brown, red, orange, yellow, green, blue, violet, grey, white. Resistors come in standard series (E12: 10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Sensors: physical → electrical → digital ================= */
type SensorMode = "thermistor" | "light (LDR)" | "ultrasonic distance" | "accelerometer tilt" | "soil moisture";
export function SensorLab({ mode: m0 = "thermistor" }: { mode?: SensorMode }) {
  const [mode, setMode] = useState<SensorMode>(m0);
  const [x, setX] = useState(25);
  const [air, setAir] = useState(20);
  const [noise, setNoise] = useState(0.02);
  const r = rng(Math.round(x * 10));
  let chain: { stage: string; value: string }[] = [];
  let code = "";
  let range0: [number, number, number, string] = [0, 100, 1, ""];
  if (mode === "thermistor") {
    range0 = [-20, 80, 0.5, "temperature (°C)"];
    const Rt = 10000 * Math.exp(3950 * (1 / (x + 273.15) - 1 / 298.15));
    const V = (3.3 * Rt) / (Rt + 10000);
    const raw = Math.round((V / 3.3) * 4095);
    chain = [
      { stage: "Physical", value: `${x} °C` },
      { stage: "Thermistor resistance (NTC 10k, β=3950)", value: `${fmt(Rt, 0)} Ω` },
      { stage: "Voltage divider output", value: `${fmt(V, 3)} V` },
      { stage: "12-bit ADC reading", value: String(raw) },
    ];
    code = `raw = adc.read()            # ${raw}\nv = raw / 4095 * 3.3        # volts\nr = 10000 * v / (3.3 - v)   # ohms\nt = 1 / (1/298.15 + math.log(r/10000)/3950) - 273.15`;
  } else if (mode === "light (LDR)") {
    range0 = [1, 10000, 1, "light (lux)"];
    const R = 500000 * x ** -0.75;
    const V = (3.3 * 10000) / (R + 10000);
    chain = [
      { stage: "Physical", value: `${x} lux` },
      { stage: "LDR resistance (approx.)", value: `${fmt(R, 0)} Ω` },
      { stage: "Divider output", value: `${fmt(V, 3)} V` },
      { stage: "ADC reading", value: String(Math.round((V / 3.3) * 4095)) },
    ];
    code = "raw = adc.read()\n# brighter → lower LDR resistance → higher voltage\nis_dark = raw < 800";
  } else if (mode === "ultrasonic distance") {
    range0 = [2, 400, 1, "distance (cm)"];
    const c = 331.3 + 0.606 * air;
    const t = ((2 * x) / 100 / c) * 1e6;
    chain = [
      { stage: "Physical", value: `${x} cm` },
      { stage: `Speed of sound at ${air} °C`, value: `${fmt(c, 1)} m/s` },
      { stage: "Echo pulse length", value: `${fmt(t, 0)} µs` },
      { stage: "Distance if code assumes 343 m/s", value: `${fmt(((t / 1e6) * 343 * 100) / 2, 1)} cm` },
    ];
    code = "trig.on(); time.sleep_us(10); trig.off()\nt = machine.time_pulse_us(echo, 1)\ndist_cm = t * 0.0343 / 2";
  } else if (mode === "accelerometer tilt") {
    range0 = [-90, 90, 1, "tilt angle (°)"];
    const a = (x * Math.PI) / 180;
    const ax = Math.sin(a) + gauss(r) * noise * 5,
      az = Math.cos(a) + gauss(r) * noise * 5;
    chain = [
      { stage: "Physical", value: `${x}° tilt` },
      { stage: "Measured gravity on x", value: `${fmt(ax, 3)} g` },
      { stage: "Measured gravity on z", value: `${fmt(az, 3)} g` },
      { stage: "Angle = atan2(ax, az)", value: `${fmt((Math.atan2(ax, az) * 180) / Math.PI, 1)}°` },
    ];
    code = "ax, ay, az = imu.accel()\nangle = math.degrees(math.atan2(ax, az))\n# noisy! smooth it (see the filtering lesson)";
  } else {
    range0 = [0, 100, 1, "soil moisture (%)"];
    const raw = Math.round(3200 - x * 18 + gauss(r) * noise * 400);
    chain = [
      { stage: "Physical", value: `${x}% water` },
      { stage: "Capacitance rises with water", value: "→ output voltage falls" },
      { stage: "ADC reading (dry≈3200, wet≈1400)", value: String(raw) },
      { stage: "Calibrated moisture", value: `${fmt(clamp(((3200 - raw) / 1800) * 100, 0, 100), 0)}%` },
    ];
    code = "raw = adc.read()\nDRY, WET = 3200, 1400   # measure these for YOUR sensor\npct = (DRY - raw) / (DRY - WET) * 100";
  }
  useEffect(() => {
    setX(range0[0] + (range0[1] - range0[0]) * 0.3);
  }, [mode]);
  return (
    <LabFrame title="How a sensor turns the world into numbers">
      <Select label="Sensor" value={mode} options={["thermistor", "light (LDR)", "ultrasonic distance", "accelerometer tilt", "soil moisture"] as SensorMode[]} onChange={setMode} />
      <div className="labgrid">
        <div className="controls">
          <Slider label={range0[3]} value={x} min={range0[0]} max={range0[1]} step={range0[2]} log={mode === "light (LDR)"} onChange={setX} />
          {mode === "ultrasonic distance" && <Slider label="Air temperature" value={air} min={-20} max={45} step={1} unit="°C" onChange={setAir} />}
          {(mode === "accelerometer tilt" || mode === "soil moisture") && <Slider label="Sensor noise" value={noise} min={0} max={0.2} step={0.005} onChange={setNoise} />}
          <pre className="out small">{code}</pre>
        </div>
        <ol className="chain">
          {chain.map((c) => (
            <li key={c.stage}>
              <small className="muted">{c.stage}</small>
              <b>{c.value}</b>
            </li>
          ))}
        </ol>
      </div>
      <p className="muted small">Every sensor is a chain: a physical effect changes an electrical property, a circuit turns it into voltage or timing, the microcontroller digitizes it, and your code converts it back to real units. Errors can enter at every link, so calibrate against a known reference.</p>
    </LabFrame>
  );
}

/* ================= Signal filtering + anomaly detection ================= */
export function SignalFilterLab({ tab: t0 = "filter" }: { tab?: "filter" | "anomaly" }) {
  const [tab, setTab] = useState<"filter" | "anomaly">(t0);
  const [noise, setNoise] = useState(0.6);
  const [spikes, setSpikes] = useState(true);
  const [win, setWin] = useState(8);
  const [alpha, setAlpha] = useState(0.2);
  const [offset, setOffset] = useState(0);
  const [gain, setGain] = useState(1);
  const [faultAt, setFaultAt] = useState(140);
  const [z, setZ] = useState(3);
  const N = 200;
  const truth = range(N).map((t) => 22 + 2 * Math.sin(t / 25));
  const raw = useMemo(() => {
    const r = rng(4);
    return truth.map((v, t) => {
      let x = v + gauss(r) * noise;
      if (spikes && r() < 0.03) x += (r() < 0.5 ? -1 : 1) * 6;
      return x;
    });
  }, [noise, spikes]);
  const cal = raw.map((v) => v * gain + offset);
  const ma = cal.map((_, t) => mean(cal.slice(Math.max(0, t - win + 1), t + 1)));
  const ema: number[] = [];
  cal.forEach((v, t) => ema.push(t ? alpha * v + (1 - alpha) * ema[t - 1] : v));
  const med = cal.map((_, t) => {
    const s = cal.slice(Math.max(0, t - win + 1), t + 1).sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  });
  const err = (f: number[]) => Math.sqrt(mean(f.map((v, t) => (v - truth[t]) ** 2)));
  const vib = useMemo(() => {
    const r = rng(8);
    return range(N).map((t) => (t > faultAt ? 2.5 : 1) * Math.sin(t * 1.7) * 0.5 + gauss(r) * 0.25 + (t > faultAt ? gauss(r) * 0.4 : 0));
  }, [faultAt]);
  const W = 20;
  const base = vib.slice(0, 60);
  const bm = mean(base.map(Math.abs)),
    bs = std(base.map(Math.abs));
  const rolling = vib.map((_, t) => mean(vib.slice(Math.max(0, t - W + 1), t + 1).map(Math.abs)));
  const zs = rolling.map((v) => (v - bm) / (bs / Math.sqrt(W) || 1));
  const firstAlert = zs.findIndex((v, t) => t > 60 && v > z);
  const falseAlerts = zs.filter((v, t) => t > 60 && t <= faultAt && v > z).length;
  return (
    <LabFrame title="Cleaning sensor signals">
      <Seg value={tab} options={["filter", "anomaly"] as const} onChange={setTab} />
      {tab === "filter" ? (
        <>
          <LineChart
            series={[
              { name: "raw", pts: cal.map((v, t) => [t, v]), color: "var(--line)", width: 1 },
              { name: "truth", pts: truth.map((v, t) => [t, v]), color: "var(--fg)", dashed: true },
              { name: `moving avg (${win})`, pts: ma.map((v, t) => [t, v]) },
              { name: `EMA (α=${alpha})`, pts: ema.map((v, t) => [t, v]) },
              { name: `median (${win})`, pts: med.map((v, t) => [t, v]) },
            ]}
            xLabel="sample"
            yLabel="°C"
            height={240}
          />
          <div className="labgrid">
            <div className="controls">
              <Slider label="Noise" value={noise} min={0} max={2} step={0.05} onChange={setNoise} />
              <Toggle label="Occasional spikes (glitches)" value={spikes} onChange={setSpikes} />
              <Slider label="Window size" value={win} min={1} max={30} step={1} onChange={setWin} />
              <Slider label="EMA α" value={alpha} min={0.01} max={1} step={0.01} onChange={setAlpha} />
              <Slider label="Calibration offset" value={offset} min={-3} max={3} step={0.05} onChange={setOffset} />
              <Slider label="Calibration gain" value={gain} min={0.8} max={1.2} step={0.005} onChange={setGain} />
            </div>
            <div className="stats">
              <Stat label="Raw error (RMS)" value={err(cal).toFixed(3)} />
              <Stat label="Moving average" value={err(ma).toFixed(3)} />
              <Stat label="EMA" value={err(ema).toFixed(3)} />
              <Stat label="Median" value={err(med).toFixed(3)} />
              <p className="muted small">Median filters ignore spikes; averages smear them. Bigger windows are smoother but lag behind real changes. EMA needs only one stored number, which is ideal on tiny microcontrollers.</p>
            </div>
          </div>
        </>
      ) : (
        <>
          <LineChart
            series={[
              { name: "vibration", pts: vib.map((v, t) => [t, v]), color: "var(--line)", width: 1 },
              { name: "rolling |amplitude|", pts: rolling.map((v, t) => [t, v]) },
            ]}
            vLines={[{ x: faultAt, label: "fault starts" }, ...(firstAlert > 0 ? [{ x: firstAlert, label: "alert" }] : [])]}
            xLabel="sample"
            yLabel="g"
            height={220}
          />
          <div className="labgrid">
            <div className="controls">
              <Slider label="When the bearing starts failing" value={faultAt} min={70} max={190} step={1} onChange={setFaultAt} />
              <Slider label="Alert threshold (z-score)" value={z} min={1} max={8} step={0.1} onChange={setZ} />
            </div>
            <div className="stats">
              <Stat label="Detection delay" value={firstAlert > faultAt ? `${firstAlert - faultAt} samples` : firstAlert > 0 ? "alert before fault" : "missed"} tone={firstAlert < 0 ? "bad" : undefined} />
              <Stat label="False alarms before fault" value={falseAlerts} tone={falseAlerts ? "warn" : "ok"} />
              <p className="muted small">The first 60 samples are treated as "healthy" to learn normal behaviour. A lower threshold catches faults sooner but raises false alarms. This is predictive maintenance in miniature.</p>
            </div>
          </div>
        </>
      )}
    </LabFrame>
  );
}

/* ================= Motors ================= */
export function MotorLab() {
  const [tab, setTab] = useState<"DC + H-bridge" | "servo" | "stepper">("DC + H-bridge");
  const [in1, setIn1] = useState(1);
  const [in2, setIn2] = useState(0);
  const [pwm, setPwm] = useState(0.7);
  const [pulse, setPulse] = useState(1.5);
  const [steps, setSteps] = useState(0);
  const [half, setHalf] = useState(false);
  const [auto, setAuto] = useState(false);
  useLoop(auto && tab === "stepper", () => setSteps((s) => s + 1), 8);
  const state = in1 && !in2 ? "forward" : !in1 && in2 ? "reverse" : in1 && in2 ? "brake (both high)" : "coast (both low)";
  const dir = in1 && !in2 ? 1 : !in1 && in2 ? -1 : 0;
  const full = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  const halfSeq = [
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, 1, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [1, 0, 0, 1],
  ];
  const seq = half ? halfSeq : full;
  const coils = seq[steps % seq.length];
  const stepAngle = half ? 0.9 : 1.8;
  const angle = (pulse - 0.5) * 90;
  return (
    <LabFrame title="Making things move: motors">
      <Seg value={tab} options={["DC + H-bridge", "servo", "stepper"] as const} onChange={setTab} />
      {tab === "DC + H-bridge" && (
        <div className="labgrid">
          <div className="pwmvis">
            <div className="motor" style={{ animationDuration: dir ? `${0.25 / Math.max(0.05, pwm)}s` : "0s", animationDirection: dir < 0 ? "reverse" : "normal", animationPlayState: dir ? "running" : "paused" }} />
            <p>
              State: <b>{state}</b>
            </p>
          </div>
          <div className="controls">
            <Toggle label="IN1 high" value={!!in1} onChange={(b) => setIn1(b ? 1 : 0)} />
            <Toggle label="IN2 high" value={!!in2} onChange={(b) => setIn2(b ? 1 : 0)} />
            <Slider label="Enable pin PWM (speed)" value={pwm} min={0} max={1} step={0.01} onChange={setPwm} />
            <p className="muted small">An H-bridge is four switches around the motor. Closing opposite pairs sends current one way or the other, reversing the motor. Never close both switches on one side: that shorts the supply ("shoot-through").</p>
          </div>
        </div>
      )}
      {tab === "servo" && (
        <div className="labgrid">
          <svg viewBox="-60 -60 120 70" width={220} aria-label="Servo">
            <path d="M -50 0 A 50 50 0 0 1 50 0" fill="none" stroke="var(--line)" strokeWidth={4} />
            <line x1={0} y1={0} x2={-45 * Math.cos((angle * Math.PI) / 180)} y2={-45 * Math.sin((angle * Math.PI) / 180)} stroke="var(--c-model)" strokeWidth={6} strokeLinecap="round" />
            <circle r={6} fill="var(--fg)" />
          </svg>
          <div className="controls">
            <Slider label="Pulse width (every 20 ms)" value={pulse} min={0.5} max={2.5} step={0.01} unit="ms" onChange={setPulse} />
            <Stat label="Angle" value={angle.toFixed(0) + "°"} />
            <p className="muted small">A hobby servo contains a motor, gearbox, potentiometer and control chip. You send the target angle as a pulse width; it uses feedback from the potentiometer to hold that position (closed-loop control).</p>
          </div>
        </div>
      )}
      {tab === "stepper" && (
        <div className="labgrid">
          <svg viewBox="-60 -60 120 120" width={220} aria-label="Stepper motor">
            {[0, 1, 2, 3].map((i) => (
              <rect key={i} x={-10} y={-55} width={20} height={14} fill={coils[i] ? "var(--c-model)" : "var(--line)"} transform={`rotate(${i * 90})`} />
            ))}
            <g transform={`rotate(${(steps * stepAngle) % 360})`}>
              <circle r={30} fill="var(--card)" stroke="var(--fg)" />
              <line x1={0} y1={0} x2={0} y2={-28} stroke="var(--fg)" strokeWidth={4} />
            </g>
          </svg>
          <div className="controls">
            <div className="row">
              <button className="primary" onClick={() => setSteps(steps + 1)}>
                Step
              </button>
              <button onClick={() => setAuto(!auto)}>{auto ? "Stop" : "Run"}</button>
              <Toggle label="Half-stepping" value={half} onChange={setHalf} />
            </div>
            <div className="stats">
              <Stat label="Steps" value={steps} />
              <Stat label="Shaft angle" value={((steps * stepAngle) % 360).toFixed(1) + "°"} />
              <Stat label="Coils A B A′ B′" value={coils.join(" ")} />
            </div>
            <p className="muted small">Energizing coils in sequence pulls the rotor one step at a time (200 steps per turn here). Position is known by counting steps, with no sensor, which is why 3D printers use steppers. Too fast and it skips steps silently.</p>
          </div>
        </div>
      )}
    </LabFrame>
  );
}
