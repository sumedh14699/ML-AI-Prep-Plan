import { useEffect, useMemo, useRef, useState } from "react";
import { pyExec, pyReady } from "../../lib/py/client";
import { rng, gauss, fmt, range, mean, std, clamp } from "../../lib/rng";
import { MLP } from "../../lib/nn";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, useLoop, Stepper } from "../ui/Controls";

/* ================= MicroPython virtual board ================= */
const PRELUDE = `
import sys, types, builtins, math, json, time
class SimEnd(Exception): pass
class _Sim:
    t = 0.0
    events = []
    limit = 20000
    buttons = {}
    pot = 0.5
    pot_wave = False
    temp = 22.0
_irqs = []
_timers = []
def _log(kind, pin, val):
    _Sim.events.append([round(_Sim.t, 3), kind, pin, val])
    if len(_Sim.events) > 15000: raise SimEnd()
def _pot():
    return 0.5 + 0.45 * math.sin(2 * math.pi * _Sim.t / 4000) if _Sim.pot_wave else _Sim.pot
def _sleep_ms(ms):
    end = _Sim.t + max(0, ms)
    while True:
        nxt = None
        for p, trig, h in _irqs:
            for a, b in _Sim.buttons.get(p.n, []):
                for et, kind in ((a, 4), (b, 8)):
                    if _Sim.t < et <= end and (trig & kind) and (nxt is None or et < nxt[0]):
                        nxt = (et, h, p)
        for tm in _timers:
            if tm['next'] <= end and (nxt is None or tm['next'] < nxt[0]):
                nxt = (tm['next'], tm, None)
        if nxt is None: break
        _Sim.t = max(_Sim.t, nxt[0])
        if nxt[2] is None:
            tm = nxt[1]
            tm['next'] = tm['next'] + tm['period'] if tm['periodic'] else float('inf')
            tm['cb'](tm['obj'])
        else:
            _log('irq', nxt[2].n, 1)
            nxt[1](nxt[2])
        if _Sim.t > _Sim.limit: raise SimEnd()
    _Sim.t = end
    if _Sim.t > _Sim.limit: raise SimEnd()

machine = types.ModuleType('machine')
class Pin:
    IN = 0; OUT = 1; PULL_UP = 2; PULL_DOWN = 3; IRQ_FALLING = 4; IRQ_RISING = 8
    def __init__(self, n, mode=1, pull=None, value=None):
        self.n = n; self.mode = mode; self._v = 0
        if value is not None: self.value(value)
    def value(self, v=None):
        if v is None:
            if self.mode == Pin.IN:
                pressed = any(a <= _Sim.t < b for a, b in _Sim.buttons.get(self.n, []))
                return 0 if pressed else 1
            return self._v
        self._v = 1 if v else 0
        _log('pin', self.n, self._v)
    def __call__(self, v=None): return self.value(v)
    def on(self): self.value(1)
    def off(self): self.value(0)
    def toggle(self): self.value(1 - self._v)
    def irq(self, handler=None, trigger=4):
        _irqs.append((self, trigger, handler))
class PWM:
    def __init__(self, pin, freq=1000, duty_u16=0):
        self.n = pin.n if isinstance(pin, Pin) else pin; self._f = freq; self._d = 0; self.duty_u16(duty_u16)
    def freq(self, f=None):
        if f is None: return self._f
        self._f = f
    def duty_u16(self, d=None):
        if d is None: return self._d
        self._d = max(0, min(65535, int(d))); _log('pwm', self.n, round(self._d / 65535, 4))
    def duty(self, d=None):
        if d is None: return self._d >> 6
        self.duty_u16(int(d) * 64)
    def deinit(self): _log('pwm', self.n, 0)
class ADC:
    ATTN_11DB = 3
    def __init__(self, pin, atten=None): self.n = pin.n if isinstance(pin, Pin) else pin
    def atten(self, a): pass
    def read_u16(self):
        v = _pot(); _log('adc', self.n, round(v, 4)); return int(v * 65535)
    def read(self):
        v = _pot(); _log('adc', self.n, round(v, 4)); return int(v * 4095)
class Timer:
    PERIODIC = 1; ONE_SHOT = 0
    def __init__(self, id=-1): pass
    def init(self, period=1000, mode=1, callback=None, freq=None):
        if freq: period = 1000 / freq
        _timers.append({'next': _Sim.t + period, 'period': period, 'periodic': mode == 1, 'cb': callback, 'obj': self})
    def deinit(self): pass
def time_pulse_us(pin, level, timeout=1000000): return 1166
machine.Pin = Pin; machine.PWM = PWM; machine.ADC = ADC; machine.Timer = Timer; machine.time_pulse_us = time_pulse_us
machine.freq = lambda *a: 240000000
machine.reset = lambda: (_ for _ in ()).throw(SimEnd())
dht = types.ModuleType('dht')
class DHT22:
    def __init__(self, pin): self.n = pin.n if isinstance(pin, Pin) else pin
    def measure(self): _sleep_ms(2)
    def temperature(self): return round(_Sim.temp + 3 * math.sin(_Sim.t / 6000), 1)
    def humidity(self): return round(55 + 10 * math.sin(_Sim.t / 9000), 1)
dht.DHT22 = DHT22; dht.DHT11 = DHT22
sys.modules['machine'] = machine; sys.modules['dht'] = dht
_orig_print = builtins.print
_orig_time = (time.sleep, getattr(time, 'sleep_ms', None), getattr(time, 'sleep_us', None), getattr(time, 'ticks_ms', None), getattr(time, 'ticks_diff', None))
def _sim_print(*a, sep=' ', end='\\n', **k):
    _log('serial', 0, sep.join(str(x) for x in a))
builtins.print = _sim_print
time.sleep = lambda s: _sleep_ms(s * 1000)
time.sleep_ms = _sleep_ms
time.sleep_us = lambda us: _sleep_ms(us / 1000)
time.ticks_ms = lambda: int(_Sim.t)
time.ticks_us = lambda: int(_Sim.t * 1000)
time.ticks_diff = lambda a, b: a - b
sys.modules['utime'] = time
`;
const RESTORE = `
builtins.print = _orig_print
time.sleep = _orig_time[0]
for _k, _v in zip(['sleep_ms','sleep_us','ticks_ms','ticks_diff'], _orig_time[1:]):
    if _v is None:
        if hasattr(time, _k): delattr(time, _k)
    else: setattr(time, _k, _v)
for _m in ('machine', 'dht', 'utime'): sys.modules.pop(_m, None)
json.dumps(_Sim.events)
`;

export interface Part {
  type: "led" | "button" | "pot" | "servo" | "dht" | "buzzer";
  pin: number;
  color?: string;
  label?: string;
}
type Ev = [number, string, number, number | string];

export function MicroSim({ code, parts = [{ type: "led", pin: 2, color: "#ff3b30" }], title = "Virtual microcontroller (MicroPython)", seconds = 10 }: { code: string; parts?: Part[]; title?: string; seconds?: number }) {
  const init = code.replace(/^\n/, "").replace(/\s+$/, "");
  const [src, setSrc] = useState(init);
  const [events, setEvents] = useState<Ev[] | null>(null);
  const [err, setErr] = useState("");
  const [status, setStatus] = useState<"idle" | "loading" | "running">("idle");
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [presses, setPresses] = useState("2-3, 6-6.4");
  const [pot, setPot] = useState(0.5);
  const [potWave, setPotWave] = useState(false);
  const [temp, setTemp] = useState(22);
  const limit = seconds * 1000;
  const btn = parts.find((p) => p.type === "button");
  const run = async () => {
    setErr("");
    setEvents(null);
    setT(0);
    setStatus("loading");
    try {
      await pyReady();
      setStatus("running");
      const ranges = presses
        .split(",")
        .map((s) => s.split("-").map((x) => parseFloat(x) * 1000))
        .filter((r) => r.length === 2 && r.every((x) => !isNaN(x)));
      const cfg = `_Sim.limit = ${limit}\n_Sim.buttons = ${JSON.stringify(btn ? { [btn.pin]: ranges } : {})}\n_Sim.buttons = {int(k): v for k, v in _Sim.buttons.items()}\n_Sim.pot = ${pot}\n_Sim.pot_wave = ${potWave ? "True" : "False"}\n_Sim.temp = ${temp}\n`;
      await pyExec(PRELUDE + cfg);
      let userErr = "";
      try {
        await pyExec(`try:\n${src.split("\n").map((l) => "    " + l).join("\n")}\nexcept SimEnd:\n    pass\n`);
      } catch (e: any) {
        userErr = String(e.message ?? e).split("\n").filter((l) => l.trim()).slice(-3).join("\n");
      }
      const json = (await pyExec(RESTORE)).value as string;
      const ev: Ev[] = JSON.parse(json);
      setEvents(ev);
      if (userErr) setErr(userErr);
      setPlaying(true);
    } catch (e: any) {
      setErr(String(e.message ?? e));
    }
    setStatus("idle");
  };
  const end = events?.length ? Math.max(limit, 0) : limit;
  useLoop(playing, () => setT((x) => (x + 33 * speed >= end ? (setPlaying(false), end) : x + 33 * speed)), 30);
  const stateAt = (pin: number) => {
    if (!events) return 0;
    let v = 0;
    for (const e of events) {
      if (e[0] > t) break;
      if (e[2] === pin && (e[1] === "pin" || e[1] === "pwm")) v = Number(e[3]);
    }
    return v;
  };
  const serial = (events ?? []).filter((e) => e[1] === "serial" && e[0] <= t);
  const digitalPins = [...new Set((events ?? []).filter((e) => e[1] === "pin" || e[1] === "pwm").map((e) => e[2]))].slice(0, 5);
  const traces = digitalPins.map((pin) => {
    const pts: [number, number][] = [[0, 0]];
    let last = 0;
    for (const e of events ?? []) {
      if (e[2] !== pin || (e[1] !== "pin" && e[1] !== "pwm")) continue;
      pts.push([e[0] / 1000, last], [e[0] / 1000, Number(e[3])]);
      last = Number(e[3]);
    }
    pts.push([end / 1000, last]);
    return { pin, pts };
  });
  const pressedNow = btn
    ? presses.split(",").some((s) => {
        const [a, b] = s.split("-").map((x) => parseFloat(x) * 1000);
        return t >= a && t < b;
      })
    : false;
  return (
    <figure className="block lab microsim">
      <figcaption>
        <span className="tag">Simulator</span> {title}
        <span className="spacer" />
        <button onClick={() => { setSrc(init); setEvents(null); setErr(""); }}>Reset code</button>
        <button className="primary" onClick={run} disabled={status !== "idle"}>
          {status === "loading" ? "Loading Python…" : status === "running" ? "Simulating…" : "▶ Flash & run"}
        </button>
      </figcaption>
      <div className="labgrid">
        <textarea aria-label="MicroPython code" spellCheck={false} value={src} onChange={(e) => setSrc(e.target.value)} rows={Math.min(22, src.split("\n").length + 1)} />
        <div>
          <div className="board">
            <div className="chip">ESP32</div>
            {parts.map((p, i) => {
              const v = stateAt(p.pin);
              if (p.type === "led")
                return (
                  <div key={i} className="part">
                    <span className="ledbig sm" style={{ background: p.color ?? "#ff3b30", opacity: 0.12 + v * 0.88, boxShadow: v > 0.05 ? `0 0 ${6 + v * 18}px ${p.color ?? "#ff3b30"}` : "none" }} />
                    <small>
                      {p.label ?? "LED"} · GPIO {p.pin}
                    </small>
                  </div>
                );
              if (p.type === "button")
                return (
                  <div key={i} className="part">
                    <span className={"btnpart " + (pressedNow ? "down" : "")} />
                    <small>button · GPIO {p.pin}</small>
                  </div>
                );
              if (p.type === "pot")
                return (
                  <div key={i} className="part">
                    <span className="knob" style={{ transform: `rotate(${((potWave ? 0.5 + 0.45 * Math.sin((2 * Math.PI * t) / 4000) : pot) - 0.5) * 270}deg)` }} />
                    <small>potentiometer · GPIO {p.pin}</small>
                  </div>
                );
              if (p.type === "servo") {
                const pulse = v * 20;
                const ang = clamp(((pulse - 0.5) / 2) * 180, 0, 180);
                return (
                  <div key={i} className="part">
                    <svg viewBox="-30 -30 60 34" width={70}>
                      <line x1={0} y1={0} x2={-24 * Math.cos((ang * Math.PI) / 180)} y2={-24 * Math.sin((ang * Math.PI) / 180)} stroke="var(--c-model)" strokeWidth={5} strokeLinecap="round" />
                      <circle r={4} fill="var(--fg)" />
                    </svg>
                    <small>
                      servo {ang.toFixed(0)}° · GPIO {p.pin}
                    </small>
                  </div>
                );
              }
              if (p.type === "buzzer")
                return (
                  <div key={i} className="part">
                    <span className={"buzz " + (v ? "on" : "")}>♪</span>
                    <small>buzzer · GPIO {p.pin}</small>
                  </div>
                );
              return (
                <div key={i} className="part">
                  <span className="dhtpart">DHT22</span>
                  <small>temp/humidity · GPIO {p.pin}</small>
                </div>
              );
            })}
          </div>
          <div className="row">
            <button onClick={() => setPlaying(!playing)} disabled={!events}>
              {playing ? "⏸" : "▶"}
            </button>
            <input type="range" min={0} max={end} value={t} onChange={(e) => { setT(+e.target.value); setPlaying(false); }} aria-label="Virtual time" className="grow" />
            <span className="muted small">{(t / 1000).toFixed(2)} s</span>
            <Select label="speed" value={String(speed)} options={["0.25", "1", "4"]} onChange={(v) => setSpeed(+v)} />
          </div>
          <pre className="out serial" aria-label="Serial monitor">{serial.slice(-12).map((e) => `[${(e[0] / 1000).toFixed(2)}s] ${e[3]}`).join("\n") || "Serial monitor (print output appears here)"}</pre>
        </div>
      </div>
      {err && <pre className="out err">{err}</pre>}
      <div className="row small">
        {btn && (
          <label className="select">
            <span>Button held during (seconds)</span>
            <input value={presses} onChange={(e) => setPresses(e.target.value)} />
          </label>
        )}
        {parts.some((p) => p.type === "pot") && (
          <>
            <Slider label="Potentiometer" value={pot} min={0} max={1} step={0.01} onChange={setPot} />
            <Toggle label="Turn it slowly back and forth" value={potWave} onChange={setPotWave} />
          </>
        )}
        {parts.some((p) => p.type === "dht") && <Slider label="Room temperature" value={temp} min={0} max={40} step={0.5} unit="°C" onChange={setTemp} />}
      </div>
      {traces.length > 0 && (
        <div>
          <small className="muted">Logic analyzer: pin levels over virtual time (PWM shown as duty 0–1)</small>
          {traces.map((tr) => (
            <LineChart key={tr.pin} series={[{ name: `GPIO ${tr.pin}`, pts: tr.pts }]} height={70} yDomain={[-0.1, 1.1]} xDomain={[0, end / 1000]} vLines={[{ x: t / 1000 }]} />
          ))}
        </div>
      )}
      <p className="muted small">The code runs in a simulated MicroPython ({seconds} s of virtual time) with fake <code>machine</code>, <code>time</code> and <code>dht</code> modules, then replays what the pins did. Buttons are wired to ground with a pull-up, so pressed reads 0. Real boards behave the same, minus the safety net.</p>
    </figure>
  );
}

/* ================= Button bounce, polling vs interrupts ================= */
export function DebounceViz() {
  const [debounce, setDebounce] = useState(0);
  const [poll, setPoll] = useState(1);
  const [seed, setSeed] = useState(1);
  const sig = useMemo(() => {
    const r = rng(seed);
    const s: number[] = [];
    const presses = [
      [20, 80],
      [140, 146],
      [200, 260],
    ];
    for (let t = 0; t < 300; t++) {
      let v = 1;
      for (const [a, b] of presses) {
        if (t >= a && t < b) v = 0;
        if ((t >= a && t < a + 6) || (t >= b && t < b + 6)) v = r() < 0.5 ? 0 : 1;
      }
      s.push(v);
    }
    return s;
  }, [seed]);
  const rawFalls = sig.filter((v, t) => t && sig[t - 1] === 1 && v === 0).length;
  let count = 0,
    lastEdge = -1e9,
    prev = 1;
  const polled: [number, number][] = [];
  const marks: number[] = [];
  for (let t = 0; t < 300; t += poll) {
    const v = sig[t];
    polled.push([t, v]);
    if (prev === 1 && v === 0 && t - lastEdge >= debounce) {
      count++;
      marks.push(t);
      lastEdge = t;
    }
    if (v !== prev && t - lastEdge < debounce) {
      /* ignored */
    }
    prev = v;
  }
  return (
    <LabFrame title="Button bounce, polling and debouncing">
      <LineChart
        series={[
          { name: "real pin (1 ms resolution)", pts: sig.flatMap((v, t) => [[t, v], [t + 1, v]] as [number, number][]), color: "var(--line)" },
          { name: "what your code samples", pts: polled.flatMap(([t, v]) => [[t, v], [t + poll, v]] as [number, number][]), color: "var(--c-model)" },
        ]}
        vLines={marks.map((m) => ({ x: m, label: "press" }))}
        xLabel="time (ms)"
        yLabel="pin level"
        yDomain={[-0.1, 1.2]}
        height={200}
      />
      <div className="labgrid">
        <div className="controls">
          <Slider label="Polling interval" value={poll} min={1} max={60} step={1} unit="ms" onChange={setPoll} />
          <Slider label="Debounce lock-out" value={debounce} min={0} max={50} step={1} unit="ms" onChange={setDebounce} />
          <button onClick={() => setSeed(seed + 1)}>Different bounce pattern</button>
        </div>
        <div className="stats">
          <Stat label="Real presses" value={3} />
          <Stat label="Falling edges on raw pin" value={rawFalls} />
          <Stat label="Presses your code counts" value={count} tone={count === 3 ? "ok" : "bad"} />
          <p className="muted small">Metal contacts bounce for a few milliseconds, so one press looks like many. A lock-out time (debounce) ignores edges right after the first. Poll too slowly and you miss the short 6 ms press entirely; an interrupt fires on the edge itself, so it never misses one, but still needs debouncing.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Serial buses: UART / I2C / SPI ================= */
export function BusViz() {
  const [proto, setProto] = useState<"UART" | "I2C" | "SPI">("UART");
  const [byte, setByte] = useState(0x4b);
  const [addr, setAddr] = useState(0x3c);
  const [step, setStep] = useState(0);
  const bits = (v: number, n: number, msbFirst = true) => range(n).map((i) => (msbFirst ? (v >> (n - 1 - i)) & 1 : (v >> i) & 1));
  type Slot = { label: string; lines: Record<string, number>; note: string };
  const slots: Slot[] = useMemo(() => {
    const s: Slot[] = [];
    if (proto === "UART") {
      s.push({ label: "idle", lines: { TX: 1 }, note: "Line idles high. Both sides agreed on the speed (baud rate) beforehand, e.g. 115200 bits/s." });
      s.push({ label: "start", lines: { TX: 0 }, note: "Start bit: the line drops to 0 so the receiver knows a byte is coming and syncs its clock." });
      bits(byte, 8, false).forEach((b, i) => s.push({ label: `b${i}`, lines: { TX: b }, note: `Data bit ${i} (UART sends least-significant bit first) = ${b}.` }));
      s.push({ label: "stop", lines: { TX: 1 }, note: "Stop bit: back to 1. Two wires (TX/RX) cross over between devices; no shared clock." });
    } else if (proto === "I2C") {
      s.push({ label: "start", lines: { SCL: 1, SDA: 0 }, note: "Start condition: SDA falls while SCL is high. Every device on the 2-wire bus wakes up and listens." });
      bits(addr, 7).forEach((b, i) => s.push({ label: `a${6 - i}`, lines: { SCL: 1, SDA: b }, note: `Address bit ${6 - i} = ${b}. Address 0x${addr.toString(16)} selects one device (e.g. 0x3C is a common OLED).` }));
      s.push({ label: "W", lines: { SCL: 1, SDA: 0 }, note: "Read/write bit: 0 = controller will write." });
      s.push({ label: "ACK", lines: { SCL: 1, SDA: 0 }, note: "The addressed device pulls SDA low to acknowledge. No ACK (NACK) means nobody has that address: check wiring or the address." });
      bits(byte, 8).forEach((b, i) => s.push({ label: `d${7 - i}`, lines: { SCL: 1, SDA: b }, note: `Data bit ${7 - i} (MSB first) = ${b}. SDA may only change while SCL is low.` }));
      s.push({ label: "ACK", lines: { SCL: 1, SDA: 0 }, note: "Device acknowledges the data byte." });
      s.push({ label: "stop", lines: { SCL: 1, SDA: 1 }, note: "Stop condition: SDA rises while SCL is high. Bus is free." });
    } else {
      s.push({ label: "CS↓", lines: { CS: 0, SCLK: 0, MOSI: 0, MISO: 0 }, note: "Chip-select goes low: this one device is now selected. Each device needs its own CS wire." });
      const miso = bits(0xa5, 8);
      bits(byte, 8).forEach((b, i) => s.push({ label: `b${7 - i}`, lines: { CS: 0, SCLK: 1, MOSI: b, MISO: miso[i] }, note: `Clock tick ${i + 1}: controller sends bit ${b} on MOSI and simultaneously receives ${miso[i]} on MISO (full duplex).` }));
      s.push({ label: "CS↑", lines: { CS: 1, SCLK: 0, MOSI: 0, MISO: 0 }, note: "Chip-select high: transaction done. SPI is fast (tens of MHz) but uses 4 wires plus one CS per device." });
    }
    return s;
  }, [proto, byte, addr]);
  const st = Math.min(step, slots.length - 1);
  const lines = Object.keys(slots[0].lines);
  const W = 30;
  return (
    <LabFrame title="Inside a serial bus, bit by bit">
      <div className="row">
        <Seg value={proto} options={["UART", "I2C", "SPI"] as const} onChange={(p) => { setProto(p); setStep(0); }} />
        <label className="select">
          <span>Byte (hex)</span>
          <input value={byte.toString(16)} onChange={(e) => setByte(clamp(parseInt(e.target.value, 16) || 0, 0, 255))} style={{ width: 60 }} />
        </label>
        {proto === "I2C" && (
          <label className="select">
            <span>Address (hex)</span>
            <input value={addr.toString(16)} onChange={(e) => setAddr(clamp(parseInt(e.target.value, 16) || 0, 0, 127))} style={{ width: 60 }} />
          </label>
        )}
        <span className="muted small">
          = {byte} = 0b{byte.toString(2).padStart(8, "0")} = '{String.fromCharCode(byte)}'
        </span>
      </div>
      <div className="tablewrap">
        <svg viewBox={`0 0 ${slots.length * W + 60} ${lines.length * 40 + 20}`} className="bussvg" style={{ minWidth: slots.length * 22 }}>
          {lines.map((ln, li) => {
            const y0 = 20 + li * 40;
            let d = "";
            slots.forEach((s, i) => {
              const yy = y0 + (s.lines[ln] ? 0 : 22);
              d += `${i ? "L" : "M"}${60 + i * W} ${yy} L${60 + (i + 1) * W} ${yy} `;
            });
            return (
              <g key={ln}>
                <text x={4} y={y0 + 14} className="tick">
                  {ln}
                </text>
                <path d={d} fill="none" stroke={ln === "SCL" || ln === "SCLK" ? "var(--muted)" : "var(--c-model)"} strokeWidth={2} />
              </g>
            );
          })}
          {slots.map((s, i) => (
            <g key={i} onClick={() => setStep(i)} style={{ cursor: "pointer" }}>
              <rect x={60 + i * W} y={6} width={W} height={lines.length * 40 + 6} fill={i === st ? "rgba(47,111,237,.15)" : "transparent"} />
              <text x={60 + i * W + W / 2} y={lines.length * 40 + 18} textAnchor="middle" className="tick">
                {s.label}
              </text>
            </g>
          ))}
        </svg>
      </div>
      <Stepper step={st} total={slots.length} setStep={setStep} speed={900} />
      <div className="detail step">{slots[st].note}</div>
    </LabFrame>
  );
}

/* ================= RTOS scheduling ================= */
interface Task {
  name: string;
  period: number;
  exec: number;
  prio: number;
}
export function RTOSViz() {
  const [tasks, setTasks] = useState<Task[]>([
    { name: "read sensor", period: 10, exec: 2, prio: 3 },
    { name: "control loop", period: 20, exec: 5, prio: 2 },
    { name: "Wi-Fi upload", period: 50, exec: 12, prio: 1 },
  ]);
  const [preempt, setPreempt] = useState(true);
  const H = 100;
  const sim = useMemo(() => {
    const timeline: (number | null)[] = [];
    const jobs: { t: number; rem: number; release: number; deadline: number }[] = [];
    const misses: { t: number; task: number }[] = [];
    let running: number | null = null;
    for (let t = 0; t < H; t++) {
      tasks.forEach((tk, i) => {
        if (t % tk.period === 0) {
          if (jobs.some((j) => j.t === i && j.rem > 0)) misses.push({ t, task: i });
          jobs.push({ t: i, rem: tk.exec, release: t, deadline: t + tk.period });
        }
      });
      const ready = jobs.filter((j) => j.rem > 0);
      let pick: (typeof jobs)[number] | undefined;
      if (!preempt && running !== null) pick = ready.find((j) => j.t === running);
      if (!pick) pick = ready.sort((a, b) => tasks[b.t].prio - tasks[a.t].prio)[0];
      if (pick) {
        pick.rem--;
        timeline.push(pick.t);
        running = pick.rem > 0 ? pick.t : null;
      } else {
        timeline.push(null);
        running = null;
      }
    }
    return { timeline, misses };
  }, [tasks, preempt]);
  const U = tasks.reduce((s, t) => s + t.exec / t.period, 0);
  const n = tasks.length;
  const bound = n * (2 ** (1 / n) - 1);
  const COLS = ["#e76f51", "#2a9d8f", "#2f6fed", "#c9a227"];
  return (
    <LabFrame title="Real-time scheduling: who gets the CPU?">
      <table className="compare">
        <thead>
          <tr>
            <th>task</th>
            <th>every (ms)</th>
            <th>needs (ms)</th>
            <th>priority</th>
          </tr>
        </thead>
        <tbody>
          {tasks.map((t, i) => (
            <tr key={i}>
              <td>
                <i className="dot" style={{ background: COLS[i] }} /> {t.name}
              </td>
              {(["period", "exec", "prio"] as const).map((k) => (
                <td key={k}>
                  <input type="number" className="num" value={t[k]} min={1} onChange={(e) => setTasks(tasks.map((x, j) => (j === i ? { ...x, [k]: Math.max(1, +e.target.value) } : x)))} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <Toggle label="Preemptive (a higher-priority task can interrupt a running one)" value={preempt} onChange={setPreempt} />
      <div className="gantt">
        {tasks.map((tk, i) => (
          <div key={i} className="grow-row">
            <span className="gl">{tk.name}</span>
            <span className="gtrack">
              {sim.timeline.map((r, t) => (
                <i key={t} style={{ background: r === i ? COLS[i] : undefined }} title={`t=${t}`} />
              ))}
              {sim.misses.filter((m) => m.task === i).map((m) => (
                <b key={m.t} className="miss" style={{ left: `${m.t}%` }} title={`deadline missed at ${m.t} ms`}>
                  ✕
                </b>
              ))}
            </span>
          </div>
        ))}
      </div>
      <div className="stats">
        <Stat label="CPU utilization" value={(U * 100).toFixed(0) + "%"} tone={U > 1 ? "bad" : U > bound ? "warn" : "ok"} />
        <Stat label="Guaranteed-safe limit (rate monotonic)" value={(bound * 100).toFixed(0) + "%"} />
        <Stat label="Deadline misses in 100 ms" value={sim.misses.length} tone={sim.misses.length ? "bad" : "ok"} />
      </div>
      <p className="muted small">An RTOS (like FreeRTOS on the ESP32) switches between tasks by priority. Give shorter-period tasks higher priority (rate monotonic). Turn off preemption and watch the slow Wi-Fi upload block the sensor task until it misses deadlines ✕.</p>
    </LabFrame>
  );
}

/* ================= MQTT broker simulator ================= */
export const topicMatch = (filter: string, topic: string) => {
  const f = filter.split("/"),
    t = topic.split("/");
  for (let i = 0; i < f.length; i++) {
    if (f[i] === "#") return true;
    if (i >= t.length) return false;
    if (f[i] !== "+" && f[i] !== t[i]) return false;
  }
  return f.length === t.length;
};
export function MQTTSim() {
  const [subs, setSubs] = useState([
    { name: "dashboard", filter: "home/+/temperature" },
    { name: "logger", filter: "home/#" },
    { name: "kitchen display", filter: "home/kitchen/#" },
  ]);
  const [topic, setTopic] = useState("home/kitchen/temperature");
  const [payload, setPayload] = useState("23.5");
  const [qos, setQos] = useState<"0" | "1" | "2">("1");
  const [retain, setRetain] = useState(false);
  const [loss, setLoss] = useState(0.2);
  const [log, setLog] = useState<{ topic: string; payload: string; qos: string; deliveries: { sub: string; result: string }[] }[]>([]);
  const [retained, setRetained] = useState<Record<string, string>>({});
  const [newSub, setNewSub] = useState({ name: "phone app", filter: "home/+/humidity" });
  const seed = useRef(1);
  const publish = (tp = topic, pl = payload) => {
    const r = rng(seed.current++);
    const deliveries = subs
      .filter((s) => topicMatch(s.filter, tp))
      .map((s) => {
        let result: string;
        if (qos === "0") result = r() < loss ? "lost (QoS 0: fire and forget)" : "delivered once";
        else if (qos === "1") {
          let tries = 1;
          while (r() < loss && tries < 6) tries++;
          result = tries > 1 && r() < 0.5 ? `delivered TWICE after ${tries} tries (QoS 1 may duplicate)` : `delivered after ${tries} tr${tries > 1 ? "ies" : "y"}`;
        } else result = "delivered exactly once (4-step handshake)";
        return { sub: s.name, result };
      });
    if (retain) setRetained((x) => ({ ...x, [tp]: pl }));
    setLog((l) => [{ topic: tp, payload: pl, qos, deliveries }, ...l].slice(0, 12));
  };
  return (
    <LabFrame title="MQTT: publish/subscribe through a broker">
      <div className="mqtt">
        <div className="mq-col">
          <h5>Publisher</h5>
          <label className="select">
            <span>Topic</span>
            <input value={topic} onChange={(e) => setTopic(e.target.value)} />
          </label>
          <label className="select">
            <span>Payload</span>
            <input value={payload} onChange={(e) => setPayload(e.target.value)} />
          </label>
          <div className="row">
            <span className="muted small">QoS</span>
            <Seg value={qos} options={["0", "1", "2"] as const} onChange={setQos} />
          </div>
          <Toggle label="Retain (broker keeps last value for new subscribers)" value={retain} onChange={setRetain} />
          <Slider label="Network packet loss" value={loss} min={0} max={0.8} step={0.05} onChange={setLoss} />
          <button className="primary" onClick={() => publish()}>
            Publish
          </button>
          <div className="row small">
            {["home/kitchen/temperature", "home/garage/temperature", "home/kitchen/humidity", "office/desk/temperature"].map((t) => (
              <button key={t} onClick={() => { setTopic(t); publish(t, payload); }}>
                {t}
              </button>
            ))}
          </div>
        </div>
        <div className="mq-broker">
          <b>Broker</b>
          <small className="muted">(e.g. Mosquitto)</small>
          {Object.keys(retained).length > 0 && (
            <div className="small">
              Retained:
              {Object.entries(retained).map(([t, p]) => (
                <div key={t}>
                  <code>{t}</code> = {p}
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="mq-col">
          <h5>Subscribers</h5>
          {subs.map((s, i) => {
            const hit = log[0]?.deliveries.find((d) => d.sub === s.name);
            return (
              <div key={i} className={"mq-sub " + (hit ? (hit.result.startsWith("lost") ? "lost" : "hit") : "")}>
                <b>{s.name}</b> <code>{s.filter}</code>
                <button onClick={() => setSubs(subs.filter((_, j) => j !== i))} aria-label="Remove subscriber">
                  ✕
                </button>
                {hit && <small>{hit.result}</small>}
              </div>
            );
          })}
          <div className="row">
            <input value={newSub.name} onChange={(e) => setNewSub({ ...newSub, name: e.target.value })} style={{ width: 90 }} aria-label="Subscriber name" />
            <input value={newSub.filter} onChange={(e) => setNewSub({ ...newSub, filter: e.target.value })} style={{ width: 140 }} aria-label="Topic filter" />
            <button
              onClick={() => {
                setSubs([...subs, newSub]);
                const rs = Object.entries(retained).filter(([t]) => topicMatch(newSub.filter, t));
                if (rs.length) setLog((l) => [{ topic: rs[0][0], payload: rs[0][1], qos: "retained", deliveries: [{ sub: newSub.name, result: "got retained value on subscribe" }] }, ...l]);
              }}
            >
              Subscribe
            </button>
          </div>
        </div>
      </div>
      <ol className="trace small">
        {log.map((m, i) => (
          <li key={i}>
            <code>{m.topic}</code> = {m.payload} (QoS {m.qos}) → {m.deliveries.length ? m.deliveries.map((d) => `${d.sub}: ${d.result}`).join("; ") : "no matching subscribers"}
          </li>
        ))}
      </ol>
      <p className="muted small">Wildcards: + matches exactly one level, # matches everything below. Publishers and subscribers never know about each other; the broker routes by topic. That decoupling is why MQTT is the default protocol for IoT telemetry.</p>
    </LabFrame>
  );
}

/* ================= Live telemetry dashboard ================= */
export function SensorDashboardSim() {
  const [running, setRunning] = useState(true);
  const [rate, setRate] = useState(5);
  const [hi, setHi] = useState(28);
  const [hyst, setHyst] = useState(1);
  const [bucket, setBucket] = useState(10);
  const data = useRef<number[]>([]);
  const alerts = useRef<{ t: number; on: boolean }[]>([]);
  const alertOn = useRef(false);
  const r = useRef(rng(3));
  const [, force] = useState(0);
  useLoop(
    running,
    () => {
      const t = data.current.length;
      const v = 25 + 3 * Math.sin(t / 30) + gauss(r.current) * 0.7 + (t % 200 > 150 ? 2.5 : 0);
      data.current.push(v);
      if (data.current.length > 2000) data.current = data.current.slice(-2000);
      if (!alertOn.current && v > hi) {
        alertOn.current = true;
        alerts.current.push({ t, on: true });
      } else if (alertOn.current && v < hi - hyst) {
        alertOn.current = false;
        alerts.current.push({ t, on: false });
      }
      force((x) => x + 1);
    },
    rate,
  );
  const d = data.current;
  const view = d.slice(-300);
  const off = d.length - view.length;
  const down = range(Math.floor(view.length / bucket)).map((i) => [off + i * bucket + bucket / 2, mean(view.slice(i * bucket, (i + 1) * bucket))] as [number, number]);
  const recent = alerts.current.filter((a) => a.t >= off);
  return (
    <LabFrame title="Telemetry dashboard: storage, downsampling, alerts">
      <LineChart
        series={[
          { name: "raw readings", pts: view.map((v, i) => [off + i, v]), color: "var(--line)", width: 1 },
          { name: `downsampled (avg of ${bucket})`, pts: down },
        ]}
        hLines={[{ y: hi, label: "alert on" }, { y: hi - hyst, label: "alert off" }]}
        vLines={recent.filter((a) => a.on).map((a) => ({ x: a.t, label: "🔔" }))}
        xLabel="reading #"
        yLabel="°C"
        height={230}
      />
      <div className="labgrid">
        <div className="controls">
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>
              {running ? "⏸ Pause stream" : "▶ Resume"}
            </button>
            <span className={"led " + (alertOn.current ? "lit" : "")} /> {alertOn.current ? "ALERT" : "normal"}
          </div>
          <Slider label="Readings per second" value={rate} min={1} max={30} step={1} onChange={setRate} />
          <Slider label="Alert threshold" value={hi} min={24} max={32} step={0.1} unit="°C" onChange={setHi} />
          <Slider label="Hysteresis (gap before clearing)" value={hyst} min={0} max={3} step={0.1} onChange={setHyst} />
          <Slider label="Downsample bucket" value={bucket} min={1} max={60} step={1} onChange={setBucket} />
        </div>
        <div className="stats">
          <Stat label="Raw points stored" value={d.length} />
          <Stat label="Downsampled points" value={Math.ceil(d.length / bucket)} />
          <Stat label="Storage saved" value={((1 - 1 / bucket) * 100).toFixed(0) + "%"} />
          <Stat label="Alert changes (visible window)" value={recent.length} tone={recent.length > 8 ? "warn" : undefined} />
          <p className="muted small">Set hysteresis to 0: noise around the threshold makes the alert flap on and off (notification spam). Time-series databases keep raw data briefly and downsampled data for months.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Node-RED-style flow ================= */
export function FlowSim() {
  const [factor, setFactor] = useState(0.1);
  const [thr, setThr] = useState(30);
  const [msgs, setMsgs] = useState<{ raw: number; c: number; route: "alert" | "store" }[]>([]);
  const [anim, setAnim] = useState<{ stage: number; route: "alert" | "store" } | null>(null);
  const r = useRef(rng(5));
  const inject = () => {
    const raw = Math.round(220 + r.current() * 140);
    const c = +(raw * factor).toFixed(1);
    const route: "alert" | "store" = c > thr ? "alert" : "store";
    setAnim({ stage: 0, route });
    [1, 2, 3].forEach((s) => setTimeout(() => setAnim({ stage: s, route }), s * 450));
    setTimeout(() => {
      setMsgs((m) => [{ raw, c, route }, ...m].slice(0, 10));
      setAnim(null);
    }, 1500);
  };
  const nodes = [
    { x: 20, y: 70, label: "inject: sensor", sub: "msg.payload = raw ADC" },
    { x: 170, y: 70, label: "function", sub: `payload × ${factor}` },
    { x: 320, y: 70, label: "switch", sub: `> ${thr} °C ?` },
    { x: 470, y: 20, label: "alert", sub: "send notification" },
    { x: 470, y: 120, label: "database", sub: "store reading" },
  ];
  const dot = anim ? (anim.stage < 3 ? nodes[anim.stage] : nodes[anim.route === "alert" ? 3 : 4]) : null;
  return (
    <LabFrame title="Flow-based IoT logic (like Node-RED)">
      <svg viewBox="0 0 600 170" className="flowsvg" aria-label="Flow">
        {[
          [0, 1],
          [1, 2],
          [2, 3],
          [2, 4],
        ].map(([a, b], i) => (
          <line key={i} x1={nodes[a].x + 110} y1={nodes[a].y + 18} x2={nodes[b].x} y2={nodes[b].y + 18} className="axis" />
        ))}
        {nodes.map((n, i) => (
          <g key={i}>
            <rect x={n.x} y={n.y} width={110} height={36} rx={8} className="flownode" />
            <text x={n.x + 8} y={n.y + 15} className="tick">
              {n.label}
            </text>
            <text x={n.x + 8} y={n.y + 29} className="tick muted">
              {n.sub}
            </text>
          </g>
        ))}
        {dot && <circle cx={dot.x + 55} cy={dot.y + 18} r={9} fill="var(--c-model)" className="msgdot" />}
      </svg>
      <div className="labgrid">
        <div className="controls">
          <button className="primary" onClick={inject} disabled={!!anim}>
            Inject a reading
          </button>
          <Slider label="Conversion factor" value={factor} min={0.05} max={0.2} step={0.005} onChange={setFactor} />
          <Slider label="Alert threshold" value={thr} min={15} max={45} step={0.5} unit="°C" onChange={setThr} />
        </div>
        <table className="mini">
          <thead>
            <tr>
              <th>raw</th>
              <th>°C</th>
              <th>route</th>
            </tr>
          </thead>
          <tbody>
            {msgs.map((m, i) => (
              <tr key={i} className={m.route === "alert" ? "bad" : ""}>
                <td>{m.raw}</td>
                <td>{m.c}</td>
                <td>{m.route}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">Each node receives a message, does one job, and passes it on. Flow tools let you wire IoT logic visually: in Node-RED the inject node would be an MQTT-in node subscribed to your sensor topic.</p>
    </LabFrame>
  );
}

/* ================= TinyML pipeline ================= */
const GEST = ["idle", "wave", "shake"] as const;
function imuWindow(g: number, r: () => number) {
  const N = 50;
  return range(N).map((i) => {
    const t = i / 50;
    if (g === 0) return [gauss(r) * 0.03, gauss(r) * 0.03, 1 + gauss(r) * 0.03];
    if (g === 1) return [0.6 * Math.sin(2 * Math.PI * (1.5 + r() * 0.2) * t) + gauss(r) * 0.08, gauss(r) * 0.08, 1 + gauss(r) * 0.08];
    return [1.4 * Math.sin(2 * Math.PI * (7 + r()) * t) + gauss(r) * 0.25, 0.9 * Math.sin(2 * Math.PI * 6 * t + 1) + gauss(r) * 0.25, 1 + gauss(r) * 0.3];
  });
}
const featsOf = (w: number[][]) => {
  const ax = w.map((v) => v[0]),
    ay = w.map((v) => v[1]);
  const zc = ax.filter((v, i) => i && Math.sign(v) !== Math.sign(ax[i - 1])).length / w.length;
  return [std(ax), std(ay), Math.max(...ax) - Math.min(...ax), zc];
};
const FNAMES = ["std x", "std y", "peak-to-peak x", "zero-crossing rate"];
const MCUS = {
  "ESP32 (520 KB RAM, 240 MHz)": { ram: 520e3, mhz: 240 },
  "Arduino Nano 33 BLE (256 KB, 64 MHz)": { ram: 256e3, mhz: 64 },
  "Raspberry Pi Pico (264 KB, 133 MHz)": { ram: 264e3, mhz: 133 },
  "Arduino Uno (2 KB, 16 MHz)": { ram: 2e3, mhz: 16 },
};
export function TinyMLLab() {
  const [tab, setTab] = useState<"1 collect" | "2 features" | "3 train" | "4 quantize + deploy">("1 collect");
  const [perClass, setPerClass] = useState(40);
  const [hidden, setHidden] = useState(8);
  const [mcu, setMcu] = useState<keyof typeof MCUS>("ESP32 (520 KB RAM, 240 MHz)");
  const [fx, setFx] = useState(0);
  const [fy, setFy] = useState(3);
  const ds = useMemo(() => {
    const r = rng(7);
    return range(perClass * 3).map((i) => {
      const g = i % 3;
      const w = imuWindow(g, r);
      return { g, w, f: featsOf(w) };
    });
  }, [perClass]);
  const train = ds.filter((_, i) => i % 5 !== 0),
    test = ds.filter((_, i) => i % 5 === 0);
  const model = useMemo(() => {
    // one-vs-rest: three small binary nets sharing architecture
    return range(3).map((c) => {
      const m = new MLP([4, hidden, 1], "relu", "sigmoid", 3 + c);
      const X = train.map((d) => d.f),
        Y = train.map((d) => (d.g === c ? 1 : 0));
      for (let e = 0; e < 300; e++) m.train(X, Y, 0.02, "adam");
      return m;
    });
  }, [ds, hidden]);
  const predict = (ms: MLP[], f: number[]) => {
    const s = ms.map((m) => m.predict(f));
    return s.indexOf(Math.max(...s));
  };
  const acc = (ms: MLP[]) => mean(test.map((d) => (predict(ms, d.f) === d.g ? 1 : 0)));
  const q8 = useMemo(
    () =>
      model.map((m) => {
        const c = new MLP([4, hidden, 1], "relu", "sigmoid", 1);
        const mx = Math.max(...m.W.flat(2).map(Math.abs));
        const sc = mx / 127;
        c.W = m.W.map((M) => M.map((row) => row.map((w) => Math.round(w / sc) * sc)));
        c.B = m.B.map((b) => [...b]);
        return c;
      }),
    [model],
  );
  const params = model.reduce((s, m) => s + m.paramCount(), 0);
  const ops = 3 * (4 * hidden + hidden) * 2;
  const M = MCUS[mcu];
  const ex = ds[[0, 1, 2].map((g) => ds.findIndex((d) => d.g === g))[fx % 3] ?? 0];
  return (
    <LabFrame title="TinyML: gesture recognition on a microcontroller">
      <div className="ragflow">
        {(["1 collect", "2 features", "3 train", "4 quantize + deploy"] as const).map((t, i) => (
          <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
            {t}
            {i < 3 && <span className="arrow">→</span>}
          </button>
        ))}
      </div>
      {tab === "1 collect" && (
        <>
          <Slider label="Recordings per gesture" value={perClass} min={5} max={100} step={5} onChange={setPerClass} />
          <div className="row3">
            {GEST.map((g, gi) => {
              const w = ds.find((d) => d.g === gi)!.w;
              return (
                <div key={g}>
                  <small className="muted">{g} (1 s at 50 Hz)</small>
                  <LineChart series={[{ name: "ax", pts: w.map((v, i) => [i, v[0]]) }, { name: "ay", pts: w.map((v, i) => [i, v[1]]) }, { name: "az", pts: w.map((v, i) => [i, v[2]]) }]} yDomain={[-2, 2.2]} height={140} />
                </div>
              );
            })}
          </div>
          <p className="muted small">Real projects record a few hundred labelled windows per class from the actual device, worn the way users will wear it. Here they are simulated accelerometer readings. Dataset: {ds.length} windows.</p>
        </>
      )}
      {tab === "2 features" && (
        <div className="labgrid">
          <LineChart series={GEST.map((g, gi) => ({ name: g, dots: true, pts: ds.filter((d) => d.g === gi).map((d) => [d.f[fx], d.f[fy]] as [number, number]) }))} xLabel={FNAMES[fx]} yLabel={FNAMES[fy]} height={240} />
          <div className="controls">
            <Select label="x feature" value={String(fx)} options={FNAMES.map((n, i) => ({ value: String(i), label: n }))} onChange={(v) => setFx(+v)} />
            <Select label="y feature" value={String(fy)} options={FNAMES.map((n, i) => ({ value: String(i), label: n }))} onChange={(v) => setFy(+v)} />
            <p className="small">Instead of feeding 150 raw numbers, we compute 4 summary features per window. Well-chosen features separate the classes and let a tiny model do the rest. On-device, the same feature code must run before inference.</p>
            {ex && <p className="muted small">Example features: {ex.f.map((v, i) => `${FNAMES[i]}=${fmt(v)}`).join(", ")}</p>}
          </div>
        </div>
      )}
      {tab === "3 train" && (
        <div className="labgrid">
          <div className="controls">
            <Slider label="Hidden neurons" value={hidden} min={2} max={32} step={1} onChange={setHidden} />
            <div className="stats">
              <Stat label="Test accuracy" value={(acc(model) * 100).toFixed(1) + "%"} />
              <Stat label="Parameters" value={params} />
            </div>
          </div>
          <table className="mini cm">
            <caption>Confusion matrix (rows = true gesture)</caption>
            <tbody>
              <tr>
                <td />
                {GEST.map((g) => (
                  <th key={g}>{g}</th>
                ))}
              </tr>
              {GEST.map((g, gi) => (
                <tr key={g}>
                  <th>{g}</th>
                  {GEST.map((_, pj) => (
                    <td key={pj} className={gi === pj ? "ok" : ""}>
                      {test.filter((d) => d.g === gi && predict(model, d.f) === pj).length}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {tab === "4 quantize + deploy" && (
        <div className="labgrid">
          <div className="controls">
            <Select label="Target microcontroller" value={mcu} options={Object.keys(MCUS) as (keyof typeof MCUS)[]} onChange={setMcu} />
            <div className="stats">
              <Stat label="float32 accuracy" value={(acc(model) * 100).toFixed(1) + "%"} />
              <Stat label="int8 accuracy" value={(acc(q8) * 100).toFixed(1) + "%"} />
              <Stat label="Model size float32" value={params * 4 + " B"} />
              <Stat label="Model size int8" value={params + " B"} />
              <Stat label="Est. inference time" value={fmt(((ops * 4) / (M.mhz * 1e6)) * 1e6, 1) + " µs"} />
              <Stat label="Fits in RAM?" value={params * 4 + 600 < M.ram * 0.5 ? "yes" : "no"} tone={params * 4 + 600 < M.ram * 0.5 ? "ok" : "bad"} />
            </div>
          </div>
          <div>
            <p className="small">Deployment steps for real hardware:</p>
            <ol className="small">
              <li>Train in Python (TensorFlow/Keras or PyTorch).</li>
              <li>Convert and quantize to int8 (TensorFlow Lite converter with a representative dataset).</li>
              <li>Embed the model bytes as a C array (xxd -i model.tflite) or use Edge Impulse to generate a library.</li>
              <li>On the device: read IMU → compute the same features → run TFLite Micro interpreter → act on the class.</li>
              <li>Measure accuracy on the device, not just in Python.</li>
            </ol>
            <p className="muted small">Timing is a rough estimate (about 4 cycles per multiply-add, no feature cost). Measure on real hardware.</p>
          </div>
        </div>
      )}
    </LabFrame>
  );
}

/* ================= Bill of materials ================= */
export function BOMLab() {
  const [rows, setRows] = useState([
    { part: "ESP32-C3 module", qty: 1, p1: 3.2, p100: 2.6, p1000: 2.1 },
    { part: "SHT40 temp/humidity sensor", qty: 1, p1: 2.4, p100: 1.7, p1000: 1.2 },
    { part: "Capacitive soil sensor", qty: 1, p1: 1.8, p100: 1.1, p1000: 0.7 },
    { part: "LiPo battery 1000 mAh", qty: 1, p1: 5.5, p100: 4.0, p1000: 3.1 },
    { part: "Charger IC + passives", qty: 1, p1: 1.2, p100: 0.6, p1000: 0.35 },
    { part: "PCB (2-layer)", qty: 1, p1: 4.0, p100: 0.9, p1000: 0.4 },
    { part: "Enclosure", qty: 1, p1: 6.0, p100: 2.5, p1000: 1.1 },
  ]);
  const [units, setUnits] = useState(100);
  const [setup, setSetup] = useState(800);
  const [assembly, setAssembly] = useState(1.5);
  const price = (r: (typeof rows)[number], n: number) => (n >= 1000 ? r.p1000 : n >= 100 ? r.p100 : r.p1);
  const unitCost = (n: number) => rows.reduce((s, r) => s + r.qty * price(r, n), 0) + assembly + setup / n;
  return (
    <LabFrame title="Bill of materials and cost at scale">
      <div className="tablewrap">
        <table className="compare">
          <thead>
            <tr>
              <th>part</th>
              <th>qty</th>
              <th>$ @1</th>
              <th>$ @100</th>
              <th>$ @1000</th>
              <th>line @{units}</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>
                  <input value={r.part} onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, part: e.target.value } : x)))} />
                </td>
                {(["qty", "p1", "p100", "p1000"] as const).map((k) => (
                  <td key={k}>
                    <input type="number" className="num" step={0.05} value={r[k]} onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, [k]: +e.target.value } : x)))} />
                  </td>
                ))}
                <td>${fmt(r.qty * price(r, units))}</td>
                <td>
                  <button onClick={() => setRows(rows.filter((_, j) => j !== i))} aria-label="Remove part">
                    ✕
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button onClick={() => setRows([...rows, { part: "new part", qty: 1, p1: 1, p100: 0.8, p1000: 0.6 }])}>＋ Add part</button>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Units to build" value={units} min={1} max={10000} log onChange={(v) => setUnits(Math.round(v))} />
          <Slider label="One-time setup (tooling, stencils, certification share)" value={setup} min={0} max={20000} step={50} unit="$" onChange={setSetup} />
          <Slider label="Assembly per unit" value={assembly} min={0} max={10} step={0.1} unit="$" onChange={setAssembly} />
          <div className="stats">
            <Stat label="Cost per unit" value={"$" + fmt(unitCost(units))} />
            <Stat label="Total" value={"$" + fmt(unitCost(units) * units, 0)} />
          </div>
        </div>
        <LineChart series={[{ name: "cost per unit", pts: [1, 3, 10, 30, 100, 300, 1000, 3000, 10000].map((n) => [Math.log10(n), unitCost(n)] as [number, number]) }]} xLabel="log10(units)" yLabel="$ per unit" height={190} vLines={[{ x: Math.log10(units), label: "you" }]} />
      </div>
      <p className="muted small">Prices are illustrative. Prototypes are expensive per unit; volume lowers part prices and spreads fixed costs. Certification (FCC/CE, radio testing) is often the largest one-off cost for a wireless product.</p>
    </LabFrame>
  );
}
