import { useEffect, useRef, useState, type ReactNode } from "react";
import { fmt } from "../../lib/rng";

export function Slider({
  label,
  value,
  min,
  max,
  step = 0.01,
  onChange,
  digits,
  unit = "",
  log = false,
}: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  digits?: number;
  unit?: string;
  log?: boolean;
}) {
  const d = digits ?? (step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);
  const toS = (v: number) => (log ? Math.log10(v) : v);
  const fromS = (s: number) => (log ? 10 ** s : s);
  return (
    <label className="slider">
      <span>
        {label}: <b>{log ? fmt(value, 3) : value.toFixed(d)}</b>
        {unit && <small> {unit}</small>}
      </span>
      <input
        type="range"
        min={toS(min)}
        max={toS(max)}
        step={log ? 0.01 : step}
        value={toS(value)}
        onChange={(e) => onChange(+fromS(+e.target.value).toPrecision(6))}
      />
    </label>
  );
}

export function Select<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: ReactNode;
  value: T;
  options: readonly T[] | { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  const opts = (options as (T | { value: T; label: string })[]).map((o) =>
    typeof o === "string" ? { value: o, label: o } : o,
  );
  return (
    <label className="select">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value as T)}>
        {opts.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Seg<T extends string>({ value, options, onChange }: { value: T; options: readonly T[]; onChange: (v: T) => void }) {
  return (
    <div className="seg" role="group">
      {options.map((o) => (
        <button key={o} className={o === value ? "on" : ""} onClick={() => onChange(o)} aria-pressed={o === value}>
          {o}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ label, value, onChange }: { label: ReactNode; value: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} /> {label}
    </label>
  );
}

export function Stat({ label, value, tone }: { label: ReactNode; value: ReactNode; tone?: "ok" | "bad" | "warn" }) {
  return (
    <div className={"statbox " + (tone ?? "")}>
      <small>{label}</small>
      <b>{value}</b>
    </div>
  );
}

/** A frame that wraps every lab with a title tag and consistent layout. */
export function LabFrame({ title, tag = "Playground", children, actions }: { title: ReactNode; tag?: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <figure className="block lab">
      <figcaption>
        <span className="tag">{tag}</span> {title}
        <span className="spacer" />
        {actions}
      </figcaption>
      {children}
    </figure>
  );
}

/** requestAnimationFrame loop that runs while `running` is true. */
export function useLoop(running: boolean, tick: () => void, fps = 30) {
  const ref = useRef(tick);
  ref.current = tick;
  useEffect(() => {
    if (!running) return;
    let id = 0,
      last = 0;
    const loop = (t: number) => {
      if (t - last >= 1000 / fps) {
        last = t;
        ref.current();
      }
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running, fps]);
}

/** Play/pause/step/scrub control for step-through visualizations. */
export function Stepper({ step, total, setStep, speed = 1200 }: { step: number; total: number; setStep: (n: number) => void; speed?: number }) {
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (step >= total - 1) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => setStep(step + 1), speed);
    return () => clearTimeout(t);
  }, [playing, step, total, speed, setStep]);
  return (
    <div className="stepper">
      <button onClick={() => setStep(0)} aria-label="First step">⏮</button>
      <button onClick={() => setStep(Math.max(0, step - 1))} aria-label="Previous step">◀</button>
      <button className="primary" onClick={() => (step >= total - 1 ? (setStep(0), setPlaying(true)) : setPlaying(!playing))}>
        {playing ? "Pause" : "Play"}
      </button>
      <button onClick={() => setStep(Math.min(total - 1, step + 1))} aria-label="Next step">▶</button>
      <input type="range" min={0} max={total - 1} value={step} onChange={(e) => setStep(+e.target.value)} aria-label="Scrub steps" />
      <span className="muted">
        {step + 1}/{total}
      </span>
    </div>
  );
}
