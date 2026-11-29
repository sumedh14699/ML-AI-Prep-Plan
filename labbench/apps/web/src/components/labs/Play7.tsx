import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean } from "../../lib/rng";
import { LineChart } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= Confusion-matrix metrics under class imbalance ================= */
export function ConfusionMetricsLab() {
  const [prev, setPrev] = useState(0.02);
  const [tpr, setTpr] = useState(0.8);
  const [fpr, setFpr] = useState(0.05);
  const N = 10000;
  const P = Math.round(N * prev),
    Ng = N - P;
  const tp = Math.round(P * tpr),
    fn = P - tp,
    fp = Math.round(Ng * fpr),
    tn = Ng - fp;
  const acc = (tp + tn) / N;
  const prec = tp + fp ? tp / (tp + fp) : 0;
  const f1 = prec + tpr ? (2 * prec * tpr) / (prec + tpr) : 0;
  const mcc = (() => {
    const d = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    return d ? (tp * tn - fp * fn) / d : 0;
  })();
  const base = Ng / N;
  const cell = (label: string, v: number, bg: string) => (
    <div style={{ background: bg, padding: 10, borderRadius: 8, textAlign: "center" }}>
      <small>{label}</small>
      <div style={{ fontSize: 20, fontWeight: 700 }}>{v}</div>
    </div>
  );
  return (
    <LabFrame title="One classifier, five scores: which one is honest?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Share of real positives" value={prev} min={0.001} max={0.5} step={0.001} digits={3} onChange={setPrev} />
          <Slider label="Recall (true-positive rate)" value={tpr} min={0} max={1} step={0.01} onChange={setTpr} />
          <Slider label="False-positive rate" value={fpr} min={0} max={0.5} step={0.005} digits={3} onChange={setFpr} />
        </div>
        <div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, maxWidth: 360 }}>
            {cell("caught (TP)", tp, "color-mix(in srgb, #2a9d8f 30%, transparent)")}
            {cell("missed (FN)", fn, "color-mix(in srgb, #e9c46a 35%, transparent)")}
            {cell("false alarm (FP)", fp, "color-mix(in srgb, #e76f51 30%, transparent)")}
            {cell("correct negative (TN)", tn, "color-mix(in srgb, var(--muted, #888) 15%, transparent)")}
          </div>
          <div className="stats">
            <Stat label="Accuracy" value={fmt(acc * 100, 1) + "%"} tone={acc > base + 0.02 ? "ok" : "warn"} />
            <Stat label="Precision" value={fmt(prec * 100, 0) + "%"} tone={prec > 0.7 ? "ok" : "bad"} />
            <Stat label="F1" value={fmt(f1, 2)} />
            <Stat label="MCC" value={fmt(mcc, 2)} tone={mcc > 0.5 ? "ok" : "warn"} />
            <Stat label="Say-never baseline accuracy" value={fmt(base * 100, 1) + "%"} />
          </div>
          <p className="muted small">When positives are rare, accuracy hugs the do-nothing baseline while precision collapses, because a small false-positive rate on a huge negative class swamps the true catches. Precision, F1 and MCC expose that; accuracy hides it.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Smoothing and forecasting ================= */
export function ExpSmoothLab() {
  const [method, setMethod] = useState("exponential");
  const [alpha, setAlpha] = useState(0.3);
  const [win, setWin] = useState(5);
  const [noise, setNoise] = useState(1.2);
  const [shift, setShift] = useState(true);
  const x = useMemo(() => {
    const r = rng(5);
    return range(80).map((t) => 20 + (shift && t > 45 ? 6 : 0) + 0.04 * t + gauss(r) * noise);
  }, [noise, shift]);
  const f: number[] = [];
  let lvl = x[0];
  x.forEach((v, t) => {
    if (method === "exponential") {
      f.push(lvl);
      lvl = alpha * v + (1 - alpha) * lvl;
    } else if (method === "moving average") f.push(t === 0 ? v : mean(x.slice(Math.max(0, t - win), t)));
    else f.push(t === 0 ? v : x[t - 1]);
  });
  const mae = mean(x.slice(10).map((v, i) => Math.abs(v - f[i + 10])));
  return (
    <LabFrame title="Smoothing vs reacting: forecast the next reading">
      <div className="labgrid">
        <div className="controls">
          <Select label="Method" value={method} options={["exponential", "moving average", "last value"]} onChange={setMethod} />
          {method === "exponential" && <Slider label="α (weight on the newest reading)" value={alpha} min={0.02} max={1} step={0.01} onChange={setAlpha} />}
          {method === "moving average" && <Slider label="Window (readings)" value={win} min={1} max={30} step={1} onChange={setWin} />}
          <Slider label="Sensor noise" value={noise} min={0.1} max={4} step={0.1} onChange={setNoise} />
          <label className="toggle">
            <input type="checkbox" checked={shift} onChange={(e) => setShift(e.target.checked)} /> A real step change at t = 45
          </label>
        </div>
        <div>
          <LineChart
            height={220}
            xLabel="time"
            yLabel="reading"
            series={[
              { name: "sensor", pts: x.map((v, t) => [t, v] as [number, number]), color: "var(--muted)", dots: true },
              { name: "one-step forecast", pts: f.map((v, t) => [t, v] as [number, number]), color: "var(--c-loss)" },
            ]}
          />
          <div className="stats">
            <Stat label="Average forecast miss" value={fmt(mae, 2)} />
          </div>
          <p className="muted small">Heavy smoothing (small α, long window) tames noise but lags behind real changes; light smoothing follows changes but also follows noise. The best setting depends on the noise level and how often the signal truly moves.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Diffusion noise schedule ================= */
export function NoiseScheduleLab() {
  const [kind, setKind] = useState("linear");
  const [betaMax, setBetaMax] = useState(0.02);
  const [t, setT] = useState(300);
  const T = 1000;
  const abar = useMemo(() => {
    if (kind === "cosine") {
      const s = 0.008;
      const f = (u: number) => Math.cos(((u / T + s) / (1 + s)) * Math.PI * 0.5) ** 2;
      return range(T + 1).map((u) => f(u) / f(0));
    }
    let a = 1;
    return range(T + 1).map((u) => (u === 0 ? 1 : (a *= 1 - (1e-4 + ((betaMax - 1e-4) * (u - 1)) / (T - 1)))));
  }, [kind, betaMax]);
  const half = abar.findIndex((a) => a < 0.5);
  const sig = useMemo(() => {
    const r = rng(2);
    return { clean: linspace(0, 6.28, 100).map((v) => Math.sin(v) + 0.4 * Math.sin(3 * v)), eps: range(100).map(() => gauss(r)) };
  }, []);
  const noisy = sig.clean.map((c, i) => Math.sqrt(abar[t]) * c + Math.sqrt(1 - abar[t]) * sig.eps[i]);
  return (
    <LabFrame title="How fast does a diffusion schedule destroy the signal?">
      <div className="labgrid">
        <div className="controls">
          <Select label="Schedule" value={kind} options={["linear", "cosine"]} onChange={setKind} />
          {kind === "linear" && <Slider label="Final noise rate β_max" value={betaMax} min={0.005} max={0.06} step={0.001} digits={3} onChange={setBetaMax} />}
          <Slider label="Timestep t" value={t} min={0} max={T} step={10} onChange={setT} />
        </div>
        <div>
          <LineChart
            height={160}
            xLabel="timestep"
            yLabel="share"
            yDomain={[0, 1]}
            series={[
              { name: "signal kept √ᾱ", pts: range(101).map((i) => [i * 10, Math.sqrt(abar[i * 10])] as [number, number]), color: "var(--c-data)" },
              { name: "noise √(1−ᾱ)", pts: range(101).map((i) => [i * 10, Math.sqrt(1 - abar[i * 10])] as [number, number]), color: "var(--c-loss)" },
            ]}
            vLines={[{ x: t, label: "t" }]}
          />
          <LineChart
            height={130}
            xLabel="position"
            yDomain={[-4, 4]}
            series={[
              { name: "clean", pts: sig.clean.map((v, i) => [i, v] as [number, number]), color: "var(--muted)" },
              { name: `noisy at t=${t}`, pts: noisy.map((v, i) => [i, v] as [number, number]), color: "var(--c-model)" },
            ]}
          />
          <div className="stats">
            <Stat label="Signal kept at t" value={fmt(Math.sqrt(abar[t]) * 100, 0) + "%"} />
            <Stat label="Half-destroyed at step" value={half > 0 ? half : "never"} />
            <Stat label="Left at the end" value={fmt(Math.sqrt(abar[T]) * 100, 1) + "%"} tone={abar[T] < 0.01 ? "ok" : "bad"} />
          </div>
          <p className="muted small">At the last step almost nothing of the image should remain, otherwise sampling from pure noise will not match what the model saw in training. The linear schedule wastes many steps near full noise; the cosine schedule destroys the signal more evenly.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Convolution output shapes and receptive field ================= */
export function ConvShapeLab() {
  const [size, setSize] = useState(64);
  const [k, setK] = useState(3);
  const [s, setS] = useState(1);
  const [pad, setPad] = useState(1);
  const [cin, setCin] = useState(3);
  const [cout, setCout] = useState(16);
  const [layers, setLayers] = useState(5);
  const out = Math.floor((size + 2 * pad - k) / s) + 1;
  const params = k * k * cin * cout + cout;
  const macs = out * out * k * k * cin * cout;
  const stack = range(layers + 1).map((i) => {
    let sz = size,
      rf = 1,
      jump = 1;
    for (let l = 0; l < i; l++) {
      sz = Math.floor((sz + 2 * pad - k) / s) + 1;
      rf += (k - 1) * jump;
      jump *= s;
    }
    return { i, sz, rf };
  });
  return (
    <LabFrame title="Convolution arithmetic: shape, parameters and receptive field">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Input size (square)" value={size} min={8} max={224} step={1} onChange={setSize} />
          <Slider label="Kernel size" value={k} min={1} max={11} step={2} onChange={setK} />
          <Slider label="Stride" value={s} min={1} max={4} step={1} onChange={setS} />
          <Slider label="Padding" value={pad} min={0} max={5} step={1} onChange={setPad} />
          <Slider label="Channels in" value={cin} min={1} max={256} step={1} onChange={setCin} />
          <Slider label="Filters (channels out)" value={cout} min={1} max={256} step={1} onChange={setCout} />
          <Slider label="Stack the same layer this many times" value={layers} min={1} max={12} step={1} onChange={setLayers} />
        </div>
        <div>
          <div className="stats">
            <Stat label="Output size" value={out > 0 ? `${out} × ${out} × ${cout}` : "invalid"} tone={out > 0 ? "ok" : "bad"} />
            <Stat label="Parameters" value={fmt(params, 0)} />
            <Stat label="Multiply-adds" value={fmt(macs / 1e6, 2) + " M"} />
          </div>
          <LineChart
            height={190}
            xLabel="layers stacked"
            series={[
              { name: "feature map size", pts: stack.filter((r) => r.sz > 0).map((r) => [r.i, r.sz] as [number, number]), color: "var(--c-model)" },
              { name: "receptive field (input pixels seen)", pts: stack.map((r) => [r.i, Math.min(r.rf, size)] as [number, number]), color: "var(--c-loss)" },
            ]}
          />
          <p className="muted small">Output = ⌊(size + 2·pad − kernel) / stride⌋ + 1. Parameters do not depend on image size, which is why convolutions scale to big images. Stride shrinks the map and makes the receptive field grow faster; padding of (k−1)/2 keeps the size at stride 1.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Voltage divider under load ================= */
export function LoadedDividerLab() {
  const [vin, setVin] = useState(5);
  const [r1, setR1] = useState(10);
  const [r2, setR2] = useState(10);
  const [rl, setRl] = useState(100);
  const par = (a: number, b: number) => (a * b) / (a + b);
  const vOut = (load: number) => (vin * par(r2, load)) / (r1 + par(r2, load));
  const ideal = (vin * r2) / (r1 + r2);
  const real = vOut(rl);
  const pts = linspace(0, 3, 60).map((e) => [e, vOut(10 ** e * 1)] as [number, number]);
  const err = ((real - ideal) / ideal) * 100;
  return (
    <LabFrame title="A divider is not a voltage source: the load pulls it down">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Supply" value={vin} min={1} max={12} step={0.1} unit=" V" onChange={setVin} />
          <Slider label="R1 (top)" value={r1} min={1} max={100} step={1} unit=" kΩ" onChange={setR1} />
          <Slider label="R2 (bottom)" value={r2} min={1} max={100} step={1} unit=" kΩ" onChange={setR2} />
          <Slider label="Load resistance" value={rl} min={1} max={1000} step={1} unit=" kΩ" onChange={setRl} />
        </div>
        <div>
          <LineChart
            height={200}
            xLabel="log10 of load resistance (kΩ)"
            yLabel="output V"
            series={[{ name: "output with load", pts, color: "var(--c-loss)" }]}
            hLines={[{ y: ideal, label: "no load", color: "var(--c-data)" }]}
            vLines={[{ x: Math.log10(rl), label: "yours" }]}
          />
          <div className="stats">
            <Stat label="No-load output" value={fmt(ideal, 2) + " V"} />
            <Stat label="With your load" value={fmt(real, 2) + " V"} tone={Math.abs(err) < 5 ? "ok" : "bad"} />
            <Stat label="Error" value={fmt(err, 1) + "%"} tone={Math.abs(err) < 5 ? "ok" : "bad"} />
            <Stat label="Current wasted in the divider" value={fmt((vin / (r1 + r2)) * 1000, 0) + " µA"} />
          </div>
          <p className="muted small">Rule of thumb: the load should be at least ten times R2 to stay within about 10% error, but lower resistors waste current. Batteries should favour high values; an ADC with low input resistance needs a buffer or a smaller R2.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= NTC thermistor and ADC resolution ================= */
export function ThermistorLab() {
  const [temp, setTemp] = useState(25);
  const [rf, setRf] = useState(10);
  const [bits, setBits] = useState(10);
  const [beta, setBeta] = useState(3950);
  const rt = (c: number) => 10 * Math.exp(beta * (1 / (c + 273.15) - 1 / 298.15)); // kΩ, 10k NTC
  const code = (c: number) => Math.round((rt(c) / (rt(c) + rf)) * (2 ** bits - 1));
  const curve = linspace(-20, 100, 80).map((c) => [c, code(c)] as [number, number]);
  const res = linspace(-20, 100, 80).map((c) => {
    const d = Math.abs(code(c + 0.5) - code(c - 0.5));
    return [c, d > 0 ? 1 / d : 5] as [number, number];
  });
  const here = (() => {
    const d = Math.abs(code(temp + 0.5) - code(temp - 0.5));
    return d > 0 ? 1 / d : Infinity;
  })();
  return (
    <LabFrame title="Thermistor + divider + ADC: how finely can you read temperature?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Temperature" value={temp} min={-20} max={100} step={1} unit=" °C" onChange={setTemp} />
          <Slider label="Fixed resistor" value={rf} min={1} max={100} step={1} unit=" kΩ" onChange={setRf} />
          <Slider label="ADC bits" value={bits} min={8} max={14} step={1} onChange={setBits} />
          <Slider label="Thermistor β" value={beta} min={3000} max={4500} step={50} onChange={setBeta} />
        </div>
        <div>
          <LineChart height={160} xLabel="°C" yLabel="ADC code" series={[{ name: "ADC code", pts: curve, color: "var(--c-model)" }]} vLines={[{ x: temp, label: "now" }]} />
          <LineChart height={130} xLabel="°C" yLabel="°C per count" yDomain={[0, 2]} series={[{ name: "resolution", pts: res.map(([c, v]) => [c, Math.min(v, 2)] as [number, number]), color: "var(--c-loss)" }]} vLines={[{ x: temp, label: "now" }]} />
          <div className="stats">
            <Stat label="Resistance" value={fmt(rt(temp), 1) + " kΩ"} />
            <Stat label="ADC code" value={code(temp)} />
            <Stat label="Resolution here" value={isFinite(here) ? fmt(here, 3) + " °C" : "flat"} tone={here < 0.1 ? "ok" : here > 0.5 ? "bad" : "warn"} />
          </div>
          <p className="muted small">The response is a curve, not a line, and sensitivity peaks where the thermistor resistance is close to the fixed resistor. Match the fixed resistor to the thermistor's value at the temperature you care about, add bits for finer steps, and linearise with the β equation in software.</p>
        </div>
      </div>
    </LabFrame>
  );
}
