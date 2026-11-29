import { useEffect, useMemo, useState } from "react";
import { rng, gauss, fmt, linspace, range, mean, clamp } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, Stepper } from "../ui/Controls";

/* ================= Networking: TCP vs UDP over a lossy link ================= */
export function NetworkLab() {
  const [loss, setLoss] = useState(0.2);
  const [rtt, setRtt] = useState(80);
  const [n, setN] = useState(24);
  const [seed, setSeed] = useState(1);
  const [proto, setProto] = useState<"UDP" | "TCP">("TCP");
  const sim = useMemo(() => {
    const r = rng(seed * 31 + proto.length);
    let t = proto === "TCP" ? rtt * 1.5 : 0; // handshake
    const pk = range(n).map((i) => {
      let tries = 0,
        delivered = false;
      const start = t;
      while (!delivered && tries < (proto === "TCP" ? 8 : 1)) {
        tries++;
        if (r() >= loss) delivered = true;
        else if (proto === "TCP") t += rtt * 2; // timeout before retry
      }
      const done = delivered ? start + (proto === "TCP" ? (tries - 1) * rtt * 2 : 0) + rtt / 2 : NaN;
      t = proto === "TCP" ? Math.max(t, start) + 5 : t + 5;
      return { i, tries, delivered, done };
    });
    const total = Math.max(...pk.filter((p) => p.delivered).map((p) => p.done), 0);
    const sent = pk.reduce((s, p) => s + p.tries, 0) + (proto === "TCP" ? 3 : 0);
    return { pk, total, sent, lost: pk.filter((p) => !p.delivered).length };
  }, [loss, rtt, n, seed, proto]);
  return (
    <LabFrame title="Send a burst of readings over a lossy link">
      <div className="pktgrid" aria-label="Packets">
        {sim.pk.map((p) => (
          <span key={p.i} className={"pkt " + (!p.delivered ? "lost" : p.tries > 1 ? "retry" : "ok")} title={`packet ${p.i + 1}: ${p.delivered ? p.tries + " attempt(s)" : "lost"}`}>
            {p.i + 1}
          </span>
        ))}
      </div>
      <div className="labgrid">
        <div className="controls">
          <Seg value={proto} options={["UDP", "TCP"] as const} onChange={setProto} />
          <Slider label="Packet loss" value={loss} min={0} max={0.7} step={0.01} onChange={setLoss} />
          <Slider label="Round-trip time" value={rtt} min={10} max={600} step={5} unit="ms" onChange={setRtt} />
          <Slider label="Packets in the burst" value={n} min={4} max={60} step={1} onChange={setN} />
          <button onClick={() => setSeed(seed + 1)}>New random losses</button>
        </div>
        <div>
          <div className="stats">
            <Stat label="Delivered" value={`${n - sim.lost} / ${n}`} tone={sim.lost ? "bad" : "ok"} />
            <Stat label="Transmissions on air" value={sim.sent} />
            <Stat label="Time until all done" value={fmt(sim.total, 0) + " ms"} />
            <Stat label="Extra airtime vs ideal" value={((sim.sent / n - 1) * 100).toFixed(0) + "%"} tone={sim.sent / n > 1.3 ? "warn" : "ok"} />
          </div>
          <p className="muted small">Green: delivered first try · amber: needed retries · red: lost. UDP never retries, so loss means missing data but no delay. TCP delivers everything (almost) but each loss costs a timeout, more radio time, and battery. Slide loss to 0.5 on TCP and watch the time explode.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Wireless link budget ================= */
const RADIOS = [
  { name: "Wi-Fi 2.4 GHz", f: 2400, tx: 17, sens: -88, rate: "6–72 Mbit/s" },
  { name: "BLE", f: 2400, tx: 4, sens: -95, rate: "1 Mbit/s" },
  { name: "Zigbee", f: 2400, tx: 8, sens: -100, rate: "250 kbit/s" },
  { name: "LoRa SF9", f: 868, tx: 14, sens: -129, rate: "1.8 kbit/s" },
  { name: "LoRa SF12", f: 868, tx: 14, sens: -137, rate: "0.3 kbit/s" },
];
export function LinkBudgetLab() {
  const [dist, setDist] = useState(200);
  const [n, setN] = useState(2.7);
  const [walls, setWalls] = useState(0);
  const env = [["free space", 2], ["open field", 2.7], ["suburban", 3.2], ["indoor / dense", 4]] as const;
  const pl = (f: number, d: number) => 20 * Math.log10(f) - 27.55 + 10 * n * Math.log10(Math.max(d, 1)) + walls * 6;
  const rows = RADIOS.map((r) => {
    const rssi = r.tx - pl(r.f, dist);
    return { ...r, rssi, margin: rssi - r.sens };
  });
  const ds = linspace(0, 4.3, 60);
  return (
    <LabFrame title="Which radios reach the sensor?">
      <div className="labgrid">
        <LineChart
          series={RADIOS.map((r, i) => ({ name: r.name, pts: ds.map((l) => [l, r.tx - pl(r.f, 10 ** l) - r.sens] as [number, number]) }))}
          hLines={[{ y: 0, label: "link fails below 0 dB margin" }]}
          vLines={[{ x: Math.log10(dist), label: `${dist} m` }]}
          xLabel="log10(distance in m)"
          yLabel="link margin (dB)"
          yDomain={[-60, 80]}
          height={250}
        />
        <div className="controls">
          <Slider label="Distance" value={dist} min={1} max={20000} log unit="m" onChange={(v) => setDist(Math.round(v))} />
          <Select label="Environment" value={String(n)} options={env.map(([l, v]) => ({ value: String(v), label: `${l} (n=${v})` }))} onChange={(v) => setN(+v)} />
          <Slider label="Walls in the way (6 dB each)" value={walls} min={0} max={8} step={1} onChange={setWalls} />
          <table className="mini">
            <thead>
              <tr>
                <th>radio</th>
                <th>RSSI</th>
                <th>margin</th>
                <th>data rate</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className={r.margin >= 6 ? "ok" : r.margin >= 0 ? "" : "bad"}>
                  <td>{r.name}</td>
                  <td>{fmt(r.rssi, 0)} dBm</td>
                  <td>{r.margin >= 0 ? "+" : ""}{fmt(r.margin, 0)} dB</td>
                  <td>{r.rate}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">Margin = received power − receiver sensitivity; keep 6–10 dB spare for fading. Move to 3 km in open field: only the slowest LoRa setting (SF12) still closes the link. Add 5 walls indoors: even Wi-Fi at 20 m struggles. Each LoRa spreading factor step buys ~2.5 dB range at double airtime.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Power timeline of a wake cycle ================= */
export function PowerTimelineLab() {
  const [phases, setPhases] = useState([
    { name: "boot", ms: 150, mA: 35, color: "#c9a227" },
    { name: "sensor read", ms: 250, mA: 25, color: "#2a9d8f" },
    { name: "Wi-Fi connect", ms: 1400, mA: 110, color: "#2f6fed" },
    { name: "transmit", ms: 300, mA: 170, color: "#e76f51" },
  ]);
  const [period, setPeriod] = useState(600);
  const [sleepUA, setSleepUA] = useState(40);
  const [batt, setBatt] = useState(2000);
  const awakeMs = phases.reduce((s, p) => s + p.ms, 0);
  const charges = phases.map((p) => (p.mA * p.ms) / 1000); // mA·s
  const sleepQ = (sleepUA / 1000) * (period - awakeMs / 1000);
  const total = charges.reduce((a, b) => a + b, 0) + sleepQ;
  const avg = total / period;
  const days = (batt * 0.8) / avg / 24;
  let t = 0;
  const pts: [number, number][] = [[0, 0.04]];
  phases.forEach((p) => {
    pts.push([t, p.mA], [t + p.ms, p.mA]);
    t += p.ms;
  });
  pts.push([t, sleepUA / 1000]);
  const upd = (i: number, k: "ms" | "mA", v: number) => setPhases(phases.map((p, j) => (j === i ? { ...p, [k]: v } : p)));
  return (
    <LabFrame title="Where does the battery go in one wake-up?">
      <div className="labgrid">
        <div>
          <LineChart series={[{ name: "current during the awake part", pts }]} xLabel="time since wake (ms)" yLabel="mA" height={190} />
          <Bars
            items={[...phases.map((p, i) => ({ label: p.name, value: charges[i], color: p.color })), { label: `sleep (${period} s cycle)`, value: sleepQ, color: "var(--muted)" }]}
            unit=" mA·s"
          />
        </div>
        <div className="controls">
          {phases.map((p, i) => (
            <div key={p.name} className="row small">
              <b style={{ minWidth: 100, color: p.color }}>{p.name}</b>
              <Slider label="ms" value={p.ms} min={10} max={5000} log onChange={(v) => upd(i, "ms", Math.round(v))} />
              <Slider label="mA" value={p.mA} min={1} max={300} log onChange={(v) => upd(i, "mA", Math.round(v))} />
            </div>
          ))}
          <Slider label="Wake every" value={period} min={10} max={7200} log unit="s" onChange={(v) => setPeriod(Math.round(v))} />
          <Slider label="Sleep current (whole board)" value={sleepUA} min={5} max={20000} log unit="µA" onChange={(v) => setSleepUA(Math.round(v))} />
          <Slider label="Battery" value={batt} min={200} max={10000} log unit="mAh" onChange={(v) => setBatt(Math.round(v))} />
          <div className="stats">
            <Stat label="Awake time" value={fmt(awakeMs / 1000, 2) + " s"} />
            <Stat label="Average current" value={fmt(avg, 3) + " mA"} />
            <Stat label="Battery life" value={fmt(days, 0) + " days"} tone={days > 365 ? "ok" : days < 30 ? "bad" : "warn"} />
          </div>
          <p className="muted small">Cut "Wi-Fi connect" (use a static IP and fast reconnect, or batch sends) and life jumps. Then raise sleep current to 5 mA (a board with a power LED): all of that cleverness is wiped out.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= OTA staged rollout ================= */
type Dev = "old" | "new" | "rolled" | "bricked";
export function OTALab() {
  const [bad, setBad] = useState(true);
  const [staged, setStaged] = useState(true);
  const [rb, setRb] = useState(0.95);
  const [seed, setSeed] = useState(1);
  const [stage, setStage] = useState(0);
  const STAGES = staged ? [0.02, 0.1, 0.5, 1] : [1];
  const N = 200;
  const state = useMemo(() => {
    const r = rng(seed);
    const order = range(N).sort(() => r() - 0.5);
    const devs: Dev[] = new Array(N).fill("old");
    let halted = false;
    const log: string[] = [];
    for (let s = 0; s < Math.min(stage, STAGES.length) && !halted; s++) {
      const upTo = Math.round(N * STAGES[s]);
      let failures = 0,
        tried = 0;
      for (let k = 0; k < upTo; k++) {
        const d = order[k];
        if (devs[d] !== "old") continue;
        tried++;
        if (bad && r() < 0.6) {
          failures++;
          devs[d] = r() < rb ? "rolled" : "bricked";
        } else devs[d] = "new";
      }
      const rate = tried ? failures / tried : 0;
      log.push(`Stage ${s + 1}: updated ${tried} devices, ${failures} failed (${(rate * 100).toFixed(0)}%)`);
      if (rate > 0.05 && s < STAGES.length - 1) {
        halted = true;
        log.push("Health check failed: rollout halted.");
      }
    }
    return { devs, halted, log };
  }, [seed, stage, bad, staged, rb]);
  const c = (d: Dev) => state.devs.filter((x) => x === d).length;
  useEffect(() => setStage(0), [staged, bad]);
  return (
    <LabFrame title="Ship a firmware update to 200 devices">
      <div className="fleet" aria-label="Fleet of 200 devices">
        {state.devs.map((d, i) => (
          <span key={i} className={"dev " + d} title={d} />
        ))}
      </div>
      <div className="labgrid">
        <div className="controls">
          <Toggle label="This update contains a severe bug (60% of updated devices fail)" value={bad} onChange={setBad} />
          <Toggle label="Staged rollout (2% → 10% → 50% → 100%, halting on >5% failures)" value={staged} onChange={setStaged} />
          <Slider label="Chance a failed device rolls back automatically" value={rb} min={0} max={1} step={0.01} onChange={setRb} />
          <div className="row">
            <button className="primary" disabled={stage >= STAGES.length || state.halted} onClick={() => setStage(stage + 1)}>
              {stage === 0 ? "Start rollout" : stage >= STAGES.length ? "Rollout complete" : "Next stage"}
            </button>
            <button onClick={() => { setStage(0); setSeed(seed + 1); }}>Reset</button>
          </div>
        </div>
        <div>
          <div className="stats">
            <Stat label="Old firmware" value={c("old")} />
            <Stat label="Updated OK" value={c("new")} tone="ok" />
            <Stat label="Rolled back" value={c("rolled")} tone="warn" />
            <Stat label="Bricked (needs a site visit)" value={c("bricked")} tone={c("bricked") ? "bad" : "ok"} />
          </div>
          <ol className="small trace">
            {state.log.map((l, i) => (
              <li key={i} className={l.startsWith("Health") ? "tr-observation" : ""}>
                {l}
              </li>
            ))}
          </ol>
          <p className="muted small">Grey: old · green: updated · amber: rolled back · red: bricked. Try the same bad update staged vs all at once. Then lower the rollback chance to see why A/B partitions matter.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Multimeter practice ================= */
export function MultimeterLab() {
  const [V, setV] = useState(9);
  const [powered, setPowered] = useState(true);
  const [mode, setMode] = useState<"DC volts" | "DC current" | "Resistance (Ω)">("DC volts");
  const [red, setRed] = useState("B");
  const [black, setBlack] = useState("D");
  const [broken, setBroken] = useState(false);
  const R = [1000, 2200, 4700]; // A–B, B–C, C–D
  const node = { A: V, B: 0, C: 0, D: 0 };
  const I = V / (R[0] + R[1] + R[2]);
  node.B = V - I * R[0];
  node.C = node.B - I * R[1];
  node.D = 0;
  const val = (k: string) => node[k as "A"];
  let reading = "";
  let note = "";
  let ok = true;
  if (red === black) {
    reading = "0.000";
    note = "Both probes on the same node.";
  } else if (mode === "DC volts") {
    reading = powered ? `${fmt(val(red) - val(black), 3)} V` : "0.000 V";
    note = powered ? "Voltage is measured in parallel, across two points. Swap the probes and the sign flips." : "Switch the supply on to measure voltage.";
  } else if (mode === "DC current") {
    if (!broken) {
      reading = "FUSE BLOWN";
      ok = false;
      note = "A current meter is a near-short circuit. Placed across a live part of an unbroken circuit it blows the fuse. Break the circuit (tick the box) and insert the meter in series.";
    } else if (new Set([red, black]).size === 2 && [red, black].every((k) => k === "B" || k === "C")) {
      reading = powered ? `${fmt(I * 1000, 3)} mA` : "0.000 mA";
      note = "The wire between B and C is removed and the meter bridges the gap, so all the current flows through it: that's a series measurement.";
    } else {
      reading = "0.000 mA";
      note = "The circuit is broken between B and C but the probes are elsewhere, so no current flows.";
    }
  } else {
    if (powered) {
      reading = "invalid";
      ok = false;
      note = "Never measure resistance on a powered circuit: the supply corrupts the reading and can damage the meter. Switch the power off first.";
    } else {
      const order = ["A", "B", "C", "D"];
      const a = order.indexOf(red),
        b = order.indexOf(black);
      const [lo, hi] = a < b ? [a, b] : [b, a];
      reading = `${range(hi - lo).reduce((s, k) => s + R[lo + k], 0)} Ω`;
      note = "Resistors between the two probes add in series. Remember the other resistors do not matter here.";
    }
  }
  const pos: Record<string, [number, number]> = { A: [40, 40], B: [150, 40], C: [260, 40], D: [260, 150] };
  return (
    <LabFrame title="Virtual multimeter">
      <div className="labgrid">
        <svg viewBox="0 0 340 190" className="circsvg" aria-label="Series circuit with test points">
          <path d="M40 150 L40 40 L90 40 M110 40 L150 40 M170 40 L200 40 M220 40 L260 40 L260 150 L40 150" fill="none" stroke="var(--fg)" strokeWidth={2} />
          {[["A", "B", "1 kΩ", 100], ["B", "C", "2.2 kΩ", 210]].map(([a, b, l, x], i) => (
            <g key={i}>
              <rect x={+x - 30} y={31} width={60} height={18} rx={3} fill="var(--card)" stroke="var(--fg)" strokeWidth={2} />
              <text x={+x} y={26} textAnchor="middle" className="tick">{l}</text>
            </g>
          ))}
          <rect x={250} y={80} width={20} height={50} rx={3} fill="var(--card)" stroke="var(--fg)" strokeWidth={2} />
          <text x={276} y={108} className="tick">4.7 kΩ</text>
          <text x={46} y={110} className="tick">{V} V</text>
          {broken && <path d="M200 30 L220 50" stroke="var(--bad)" strokeWidth={3} />}
          {Object.entries(pos).map(([k, [x, y]]) => (
            <g key={k}>
              <circle cx={x} cy={y} r={7} fill={k === red ? "#d1453b" : k === black ? "#111" : "var(--accent)"} stroke="#fff" />
              <text x={x} y={y - 12} textAnchor="middle" className="tick">{k}</text>
            </g>
          ))}
        </svg>
        <div className="controls">
          <Toggle label="Circuit powered" value={powered} onChange={setPowered} />
          <Slider label="Supply" value={V} min={3} max={12} step={0.5} unit="V" onChange={setV} />
          <Select label="Meter mode" value={mode} options={["DC volts", "DC current", "Resistance (Ω)"] as const} onChange={setMode} />
          <div className="row">
            <Select label="Red probe on" value={red} options={["A", "B", "C", "D"]} onChange={setRed} />
            <Select label="Black probe on" value={black} options={["A", "B", "C", "D"]} onChange={setBlack} />
          </div>
          <Toggle label="Break the wire between B and C (to measure current)" value={broken} onChange={setBroken} />
          <div className={"meter " + (ok ? "" : "bad")} aria-live="polite">
            {reading}
          </div>
          <p className="small">{note}</p>
          <p className="muted small">Try: volts across each resistor (they add up to the supply), then current in series, then resistance with the power off. Then deliberately make each mistake to see what happens.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Architecture placement game ================= */
type Loc = "device" | "gateway" | "cloud";
interface Fn {
  name: string;
  need: string;
  offline?: boolean; // must work without internet
  big?: boolean; // needs a large model / lots of memory
  raw?: number; // kB/day produced if this runs remotely (raw data to ship)
  fast?: number; // required reaction time in ms
  priv?: boolean;
}
const SCEN: Record<string, { fns: Fn[]; gw: boolean }> = {
  "Smart greenhouse": {
    gw: true,
    fns: [
      { name: "Pump safety limit (max 20 s)", need: "must work when Wi-Fi is down", offline: true, fast: 50 },
      { name: "Soil moisture smoothing", need: "filter noise from 1 Hz readings", raw: 80 },
      { name: "Watering schedule from weather forecast", need: "needs internet data", big: true },
      { name: "Plant disease detection from photos", need: "large vision model, camera images", big: true, raw: 40000, priv: true },
      { name: "Long-term dashboards and history", need: "storage for years of data", big: true },
    ],
  },
  "Factory vibration monitor": {
    gw: true,
    fns: [
      { name: "Emergency stop on severe vibration", need: "reaction under 20 ms", offline: true, fast: 20 },
      { name: "FFT feature extraction (2 kHz data)", need: "raw stream is huge", raw: 170000 },
      { name: "Anomaly score per machine", need: "small model, local baseline", offline: true },
      { name: "Compare across 500 machines", need: "needs the whole fleet's data", big: true },
      { name: "Retrain models monthly", need: "GPU and history", big: true },
    ],
  },
  "Wearable health band": {
    gw: false,
    fns: [
      { name: "Fall detection", need: "immediate, offline, private", offline: true, fast: 100, priv: true },
      { name: "Heart-rate filtering", need: "continuous 50 Hz signal", raw: 8000, priv: true },
      { name: "Sleep-stage classification", need: "overnight, can finish later", priv: true },
      { name: "Long-term trends and doctor report", need: "large storage", big: true },
    ],
  },
};
export function PlacementLab({ scenario = "Smart greenhouse" }: { scenario?: string }) {
  const [sc, setSc] = useState(scenario);
  const S = SCEN[sc];
  const [loc, setLoc] = useState<Record<string, Loc>>({});
  const get = (f: Fn): Loc => loc[sc + f.name] ?? "cloud";
  const issues: { f: string; msg: string; bad: boolean }[] = [];
  let kb = 0,
    battery = 0;
  const locs: Loc[] = S.gw ? ["device", "gateway", "cloud"] : ["device", "cloud"];
  S.fns.forEach((f) => {
    const l = get(f);
    if (f.offline && l === "cloud") issues.push({ f: f.name, msg: "stops working when the internet is down", bad: true });
    if (f.big && l === "device") issues.push({ f: f.name, msg: "too big for a microcontroller", bad: true });
    if (f.fast && l === "cloud") issues.push({ f: f.name, msg: `cloud round trip (~150 ms) is slower than the ${f.fast} ms needed`, bad: true });
    if (f.priv && l === "cloud") issues.push({ f: f.name, msg: "private data leaves the premises", bad: false });
    // raw data only crosses the internet if the function runs in the cloud; at the gateway or device only results are sent
    if (f.raw) kb += l === "cloud" ? f.raw : l === "gateway" ? f.raw * 0.01 : f.raw * 0.001;
    if (l === "device") battery += 1;
  });
  const bad = issues.filter((i) => i.bad).length;
  const score = Math.max(0, 100 - bad * 25 - issues.filter((i) => !i.bad).length * 8 - Math.min(30, Math.log10(1 + kb) * 6) - battery * 2);
  return (
    <LabFrame title="Place each function: device, gateway or cloud?">
      <Select label="Scenario" value={sc} options={Object.keys(SCEN)} onChange={setSc} />
      <div className="placelist">
        {S.fns.map((f) => (
          <div key={f.name} className="placerow">
            <div>
              <b>{f.name}</b>
              <br />
              <small className="muted">{f.need}</small>
            </div>
            <Seg value={get(f)} options={locs} onChange={(v) => setLoc((l) => ({ ...l, [sc + f.name]: v }))} />
          </div>
        ))}
      </div>
      <div className="stats">
        <Stat label="Design score" value={Math.round(score)} tone={score >= 85 ? "ok" : score >= 60 ? "warn" : "bad"} />
        <Stat label="Data sent upstream" value={kb < 1024 ? fmt(kb, 0) + " kB/day" : fmt(kb / 1024, 0) + " MB/day"} />
        <Stat label="Problems" value={bad} tone={bad ? "bad" : "ok"} />
      </div>
      {issues.length === 0 ? <p className="okline">No problems found. Could anything move closer to the device to save bandwidth?</p> : (
        <ul className="warnlist">
          {issues.map((i, k) => (
            <li key={k} style={{ color: i.bad ? "var(--bad)" : "var(--warn)" }}>
              <b>{i.f}:</b> {i.msg}
            </li>
          ))}
        </ul>
      )}
      <p className="muted small">Rules of thumb behind the scoring: safety and fast reactions run on the device, heavy models and fleet-wide analytics run in the cloud, and raw high-rate data is reduced before it is sent.</p>
    </LabFrame>
  );
}

/* ================= PCB decoupling ringing ================= */
export function DecouplingLab() {
  const [dist, setDist] = useState(15);
  const [cnF, setCnF] = useState(100);
  const [two, setTwo] = useState(false);
  const [step, setStep] = useState(0.6);
  const sim = useMemo(() => {
    const dt = 0.05e-9,
      T = 500e-9,
      n = Math.round(T / dt);
    const Ls = 25e-9,
      Lc = dist * 0.9e-9 + 0.6e-9,
      Rc = 0.08,
      C = cnF * 1e-9 + (two ? 10e-9 : 0),
      Vdd = 3.3;
    let ic = 0,
      vc = Vdd;
    const out: [number, number][] = [];
    let minV = Vdd;
    for (let k = 0; k < n; k++) {
      const t = k * dt;
      const il = t < 50e-9 ? 0 : t < 55e-9 ? (step * (t - 50e-9)) / 5e-9 : step;
      const dil = t >= 50e-9 && t < 55e-9 ? step / 5e-9 : 0;
      const a = (Vdd - vc - Rc * ic - Ls * dil) / (Ls + Lc);
      ic += a * dt;
      vc += (ic / C) * dt;
      const v = vc + Rc * ic + Lc * a;
      out.push([t * 1e9, v]);
      if (v < minV) minV = v;
      void il;
    }
    return { out: out.filter((_, i) => i % 4 === 0), minV };
  }, [dist, cnF, two, step]);
  const droop = (3.3 - sim.minV) * 1000;
  return (
    <LabFrame title="Supply droop when the chip suddenly draws current">
      <div className="labgrid">
        <LineChart series={[{ name: "voltage at the chip pin", pts: sim.out }]} yDomain={[2.4, 3.5]} hLines={[{ y: 3.0, label: "3.0 V: brown-out risk" }]} xLabel="time (ns)" yLabel="V" height={230} />
        <div className="controls">
          <Slider label="Distance capacitor ↔ chip pin (trace length)" value={dist} min={1} max={60} step={1} unit="mm" onChange={setDist} />
          <Slider label="Decoupling capacitor" value={cnF} min={1} max={1000} log unit="nF" onChange={(v) => setCnF(Math.round(v))} />
          <Toggle label="Add a second 10 nF capacitor (helps fast edges)" value={two} onChange={setTwo} />
          <Slider label="Load current step" value={step} min={0.1} max={1.5} step={0.05} unit="A" onChange={setStep} />
          <div className="stats">
            <Stat label="Worst droop" value={fmt(droop, 0) + " mV"} tone={droop > 300 ? "bad" : droop > 150 ? "warn" : "ok"} />
            <Stat label="Lowest voltage" value={fmt(sim.minV, 2) + " V"} tone={sim.minV < 3.0 ? "bad" : "ok"} />
            <Stat label="Trace inductance" value={fmt(dist * 0.9 + 0.6, 1) + " nH"} />
          </div>
          <p className="muted small">Every millimetre of trace adds ~1 nH of inductance, which resists sudden current. Slide the distance from 2 to 40 mm and watch the dip deepen and ring. A bigger capacitor helps much less than a closer one. This is why the 100 nF capacitor goes right next to the power pin. (A simplified model with exaggerated inductances to make the effect visible; real boards have more capacitors and planes.)</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Plant watering simulation ================= */
export function PlantSimLab() {
  const [thr, setThr] = useState(30);
  const [secs, setSecs] = useState(8);
  const [cool, setCool] = useState(60);
  const [noise, setNoise] = useState(4);
  const [median, setMedian] = useState(false);
  const [heat, setHeat] = useState(4);
  const sim = useMemo(() => {
    const r = rng(9);
    let m = 55,
      last = -1e9,
      water = 0,
      waterings = 0,
      low = 0,
      high = 0;
    const real: [number, number][] = [],
      meas: [number, number][] = [];
    const markers: number[] = [];
    const days = 10,
      stepMin = 10,
      N = (days * 24 * 60) / stepMin;
    for (let i = 0; i < N; i++) {
      const tMin = i * stepMin,
        hour = (tMin / 60) % 24;
      const temp = 20 + heat + 6 * Math.sin(((hour - 9) / 24) * 2 * Math.PI);
      m -= (0.012 + 0.0016 * Math.max(0, temp - 15)) * stepMin * 0.55; // evapotranspiration
      const sample = () => m + gauss(r) * noise;
      const reading = median ? [sample(), sample(), sample(), sample(), sample()].sort((a, b) => a - b)[2] : sample();
      if (reading < thr && tMin - last >= cool) {
        m += secs * 1.1;
        water += secs * 0.01;
        waterings++;
        last = tMin;
        markers.push(tMin / 1440);
      }
      m = clamp(m, 0, 100);
      if (m < 20) low += stepMin / 60;
      if (m > 85) high += stepMin / 60;
      if (i % 3 === 0) {
        real.push([tMin / 1440, m]);
        meas.push([tMin / 1440, reading]);
      }
    }
    return { real, meas, water, waterings, low, high, markers };
  }, [thr, secs, cool, noise, median, heat]);
  return (
    <LabFrame title="Tune the watering rule on 10 simulated days">
      <LineChart
        series={[
          { name: "sensor reading", pts: sim.meas, color: "var(--line)", width: 1 },
          { name: "true soil moisture", pts: sim.real, color: "var(--c-data)" },
        ]}
        hLines={[{ y: thr, label: "water below" }, { y: 20, label: "stress", color: "var(--bad)" }]}
        vLines={sim.markers.map((x) => ({ x }))}
        xLabel="day"
        yLabel="soil moisture %"
        yDomain={[0, 100]}
        height={240}
      />
      <div className="labgrid">
        <div className="controls">
          <Slider label="Water when reading below" value={thr} min={10} max={60} step={1} unit="%" onChange={setThr} />
          <Slider label="Pump time per watering" value={secs} min={1} max={20} step={1} unit="s (limit 20)" onChange={setSecs} />
          <Slider label="Cooldown between waterings" value={cool} min={10} max={600} step={10} unit="min" onChange={setCool} />
          <Slider label="Sensor noise (std)" value={noise} min={0} max={12} step={0.5} unit="%" onChange={setNoise} />
          <Toggle label="Median of 5 readings" value={median} onChange={setMedian} />
          <Slider label="Heat wave (extra °C)" value={heat} min={0} max={15} step={1} onChange={setHeat} />
        </div>
        <div className="stats">
          <Stat label="Waterings" value={sim.waterings} />
          <Stat label="Water used" value={fmt(sim.water, 2) + " L"} />
          <Stat label="Hours stressed (<20%)" value={fmt(sim.low, 0)} tone={sim.low > 2 ? "bad" : "ok"} />
          <Stat label="Hours waterlogged (>85%)" value={fmt(sim.high, 0)} tone={sim.high > 2 ? "bad" : "ok"} />
          <p className="muted small">Raise noise to 10: the noisy reading dips below the threshold by chance and triggers needless waterings. Switch on the median filter and the waterings drop. Then shorten the cooldown and see overshoot. Finally add a heat wave and check the plant never gets stressed.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Edge vs cloud under outages ================= */
export function EdgeCloudLab() {
  const [outage, setOutage] = useState(0.2);
  const [evPerHour, setEv] = useState(6);
  const [rate, setRate] = useState(32);
  const [seed, setSeed] = useState(1);
  const sim = useMemo(() => {
    const r = rng(seed);
    const mins = 60 * 24;
    const online = range(mins).map(() => true);
    // outages as contiguous blocks of ~20 minutes
    let m = 0;
    while (m < mins) {
      if (r() < outage / 20) {
        const len = 10 + Math.floor(r() * 30);
        for (let k = 0; k < len && m + k < mins; k++) online[m + k] = false;
        m += len;
      } else m++;
    }
    const events = range(mins).filter(() => r() < evPerHour / 60);
    const cloud = events.filter((e) => online[e]);
    const edgeLat = 40;
    const cloudLat = (e: number) => 150;
    const strat = {
      "all raw to cloud": { mb: (rate * 86400 * (online.filter(Boolean).length / mins)) / 1000, caught: cloud.length, lat: cloudLat(0) },
      "edge detects, uploads event clips": { mb: (events.length * 30 * rate) / 1000, caught: events.length, lat: edgeLat },
      "edge detects, uploads only labels": { mb: events.length * 0.002, caught: events.length, lat: edgeLat },
    };
    return { n: events.length, strat, offline: 1 - online.filter(Boolean).length / mins };
  }, [outage, evPerHour, rate, seed]);
  const names = Object.keys(sim.strat) as (keyof typeof sim.strat)[];
  return (
    <LabFrame title="A day of events: where should detection run?">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Share of the day the internet is down" value={outage} min={0} max={0.6} step={0.01} onChange={setOutage} />
          <Slider label="Important events per hour" value={evPerHour} min={1} max={30} step={1} onChange={setEv} />
          <Slider label="Raw sensor data rate" value={rate} min={1} max={500} log unit="kB/s" onChange={(v) => setRate(Math.round(v))} />
          <button onClick={() => setSeed(seed + 1)}>Different day</button>
          <p className="small">
            {sim.n} events happened; the internet was down {(sim.offline * 100).toFixed(0)}% of the time.
          </p>
        </div>
        <div>
          <table className="compare">
            <thead>
              <tr>
                <th>strategy</th>
                <th>events caught</th>
                <th>reaction time</th>
                <th>data uploaded / day</th>
              </tr>
            </thead>
            <tbody>
              {names.map((k) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td className={sim.strat[k].caught < sim.n ? "bad" : "ok"}>
                    {sim.strat[k].caught} / {sim.n}
                  </td>
                  <td>{sim.strat[k].lat} ms</td>
                  <td>{sim.strat[k].mb < 1 ? fmt(sim.strat[k].mb * 1000, 1) + " kB" : fmt(sim.strat[k].mb, 0) + " MB"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Bars items={names.map((k) => ({ label: k, value: Math.log10(Math.max(sim.strat[k].mb, 0.001) * 1000), color: "var(--accent)" }))} unit=" (log10 kB)" />
          <p className="muted small">Cloud-only misses every event during an outage and ships enormous data. Detecting on the device catches all events with sub-100 ms reaction and uploads a tiny fraction.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Python line-by-line tracer ================= */
interface TStep {
  line: number;
  vars: Record<string, string>;
  note: string;
  out?: string;
}
const PROGRAMS: Record<string, { code: string[]; steps: TStep[] }> = {
  "sum a list": {
    code: ["readings = [3, 8, 5]", "total = 0", "for r in readings:", "    total = total + r", "print(total)"],
    steps: [
      { line: 0, vars: { readings: "[3, 8, 5]" }, note: "Create a list and give it the name readings." },
      { line: 1, vars: { readings: "[3, 8, 5]", total: "0" }, note: "A running total starts at 0." },
      { line: 2, vars: { readings: "[3, 8, 5]", total: "0", r: "3" }, note: "The loop takes the first item: r = 3." },
      { line: 3, vars: { readings: "[3, 8, 5]", total: "3", r: "3" }, note: "0 + 3 = 3." },
      { line: 2, vars: { readings: "[3, 8, 5]", total: "3", r: "8" }, note: "Next item: r = 8." },
      { line: 3, vars: { readings: "[3, 8, 5]", total: "11", r: "8" }, note: "3 + 8 = 11." },
      { line: 2, vars: { readings: "[3, 8, 5]", total: "11", r: "5" }, note: "Last item: r = 5." },
      { line: 3, vars: { readings: "[3, 8, 5]", total: "16", r: "5" }, note: "11 + 5 = 16." },
      { line: 4, vars: { readings: "[3, 8, 5]", total: "16", r: "5" }, note: "The loop is finished, so print the total.", out: "16" },
    ],
  },
  "filter with a comprehension": {
    code: ["temps = [18, 25, 31, 22]", "hot = [t for t in temps if t > 24]", "print(hot)"],
    steps: [
      { line: 0, vars: { temps: "[18, 25, 31, 22]" }, note: "A list of four temperatures." },
      { line: 1, vars: { temps: "[18, 25, 31, 22]", t: "18", "t > 24": "False" }, note: "t = 18: 18 > 24 is False, so it is skipped." },
      { line: 1, vars: { temps: "[18, 25, 31, 22]", t: "25", "t > 24": "True", hot: "[25] (so far)" }, note: "t = 25: True, so 25 is kept." },
      { line: 1, vars: { temps: "[18, 25, 31, 22]", t: "31", "t > 24": "True", hot: "[25, 31] (so far)" }, note: "t = 31: kept." },
      { line: 1, vars: { temps: "[18, 25, 31, 22]", t: "22", "t > 24": "False", hot: "[25, 31] (so far)" }, note: "t = 22: skipped." },
      { line: 1, vars: { temps: "[18, 25, 31, 22]", hot: "[25, 31]" }, note: "The finished list is assigned to hot." },
      { line: 2, vars: { temps: "[18, 25, 31, 22]", hot: "[25, 31]" }, note: "Print it.", out: "[25, 31]" },
    ],
  },
  "count with a dictionary": {
    code: ["words = ['a', 'b', 'a']", "counts = {}", "for w in words:", "    counts[w] = counts.get(w, 0) + 1", "print(counts)"],
    steps: [
      { line: 0, vars: { words: "['a', 'b', 'a']" }, note: "Three words, 'a' appears twice." },
      { line: 1, vars: { words: "['a', 'b', 'a']", counts: "{}" }, note: "An empty dictionary." },
      { line: 2, vars: { words: "['a', 'b', 'a']", counts: "{}", w: "'a'" }, note: "First word: 'a'." },
      { line: 3, vars: { words: "['a', 'b', 'a']", counts: "{'a': 1}", w: "'a'" }, note: "get('a', 0) is 0 (not there yet), so store 0 + 1." },
      { line: 2, vars: { words: "['a', 'b', 'a']", counts: "{'a': 1}", w: "'b'" }, note: "Second word: 'b'." },
      { line: 3, vars: { words: "['a', 'b', 'a']", counts: "{'a': 1, 'b': 1}", w: "'b'" }, note: "New key 'b' gets 1." },
      { line: 2, vars: { words: "['a', 'b', 'a']", counts: "{'a': 1, 'b': 1}", w: "'a'" }, note: "Third word: 'a' again." },
      { line: 3, vars: { words: "['a', 'b', 'a']", counts: "{'a': 2, 'b': 1}", w: "'a'" }, note: "get('a') is 1, so it becomes 2." },
      { line: 4, vars: { words: "['a', 'b', 'a']", counts: "{'a': 2, 'b': 1}" }, note: "Print the result.", out: "{'a': 2, 'b': 1}" },
    ],
  },
};
export function TraceLab() {
  const [prog, setProg] = useState("sum a list");
  const [i, setI] = useState(0);
  const P = PROGRAMS[prog];
  const s = P.steps[Math.min(i, P.steps.length - 1)];
  const out = P.steps.slice(0, i + 1).filter((x) => x.out).map((x) => x.out);
  return (
    <LabFrame title="Watch Python run, one line at a time">
      <Select label="Program" value={prog} options={Object.keys(PROGRAMS)} onChange={(p) => { setProg(p); setI(0); }} />
      <div className="labgrid">
        <div className="buglines">
          {P.code.map((l, k) => (
            <div key={k} className={"bugline " + (k === s.line ? "right" : "")}>
              <span className="ln">{k + 1}</span>
              <code>{l}</code>
            </div>
          ))}
        </div>
        <div>
          <table className="mini">
            <thead>
              <tr>
                <th>name</th>
                <th>value now</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(s.vars).map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {out.length > 0 && <pre className="out small">{out.join("\n")}</pre>}
        </div>
      </div>
      <Stepper step={i} total={P.steps.length} setStep={setI} speed={1400} />
      <div className="detail step">{s.note}</div>
    </LabFrame>
  );
}

/* ================= Environment / dependency conflict ================= */
export function EnvLab() {
  const [useVenv, setUseVenv] = useState(false);
  const [global, setGlobal] = useState("none");
  const [venvA, setVenvA] = useState("none");
  const [venvB, setVenvB] = useState("none");
  const [log, setLog] = useState<string[]>([]);
  const need = { "Project A (old code)": "1.26", "Project B (new code)": "2.1" };
  const run = (proj: keyof typeof need) => {
    const have = useVenv ? (proj.startsWith("Project A") ? venvA : venvB) : global;
    const ok = have === need[proj];
    setLog((l) => [`${ok ? "✅" : "❌"} ${proj} needs numpy ${need[proj]}; environment has ${have === "none" ? "nothing" : have}` + (ok ? "" : have === "none" ? ": ModuleNotFoundError" : ": version mismatch, code breaks"), ...l].slice(0, 8));
  };
  const install = (v: string, proj?: "A" | "B") => {
    if (useVenv) (proj === "A" ? setVenvA : setVenvB)(v);
    else setGlobal(v);
    setLog((l) => [`$ pip install numpy==${v}` + (useVenv ? `   (inside project ${proj}'s .venv)` : "   (global Python)"), ...l].slice(0, 8));
  };
  return (
    <LabFrame title="Why every project gets its own environment">
      <Toggle label="Use a separate .venv per project" value={useVenv} onChange={(v) => { setUseVenv(v); setLog([]); }} />
      <div className="labgrid">
        <div className="controls">
          {useVenv ? (
            <>
              <b>Project A .venv</b>: numpy {venvA}
              <div className="row">
                <button onClick={() => install("1.26", "A")}>pip install numpy==1.26</button>
                <button onClick={() => install("2.1", "A")}>pip install numpy==2.1</button>
              </div>
              <b>Project B .venv</b>: numpy {venvB}
              <div className="row">
                <button onClick={() => install("1.26", "B")}>pip install numpy==1.26</button>
                <button onClick={() => install("2.1", "B")}>pip install numpy==2.1</button>
              </div>
            </>
          ) : (
            <>
              <b>Global Python</b>: numpy {global}
              <div className="row">
                <button onClick={() => install("1.26")}>pip install numpy==1.26</button>
                <button onClick={() => install("2.1")}>pip install numpy==2.1</button>
              </div>
            </>
          )}
          <div className="row">
            <button className="primary" onClick={() => run("Project A (old code)")}>Run Project A</button>
            <button className="primary" onClick={() => run("Project B (new code)")}>Run Project B</button>
          </div>
        </div>
        <ul className="small tracelog">
          {log.map((l, k) => (
            <li key={k}>{l}</li>
          ))}
        </ul>
      </div>
      <p className="muted small">With one global Python, installing the version one project needs breaks the other: you can't make both work. With a .venv per project, each gets exactly its own version. Toggle the switch and try to make both projects succeed.</p>
    </LabFrame>
  );
}
