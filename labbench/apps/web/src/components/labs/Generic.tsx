import { useMemo, useState } from "react";
import { LineChart, Bars, type Series } from "../ui/Chart";
import { LabFrame, Slider, Stat, Toggle } from "../ui/Controls";
import { useProgress } from "../../store";
import { useLessonId } from "../../lessonContext";
import { fmt, linspace } from "../../lib/rng";

export interface Inp {
  id: string;
  label: string;
  min?: number;
  max?: number;
  step?: number;
  value: number;
  unit?: string;
  log?: boolean;
  options?: { label: string; value: number }[];
}
export interface FormulaResult {
  outputs?: { label: string; value: number | string; unit?: string; digits?: number; tone?: "ok" | "bad" | "warn" }[];
  plot?: { series: Series[]; xLabel?: string; yLabel?: string; logY?: boolean; vLines?: { x: number; label?: string }[]; hLines?: { y: number; label?: string }[]; yDomain?: [number, number] };
  bars?: { label: string; value: number; color?: string }[];
  barsUnit?: string;
  note?: string;
  warn?: string;
}

function Inputs({ inputs, v, setV }: { inputs: Inp[]; v: Record<string, number>; setV: (f: (o: Record<string, number>) => Record<string, number>) => void }) {
  return (
    <>
      {inputs.map((i) =>
        i.options ? (
          <label className="select" key={i.id}>
            <span>{i.label}</span>
            <select value={v[i.id]} onChange={(e) => setV((o) => ({ ...o, [i.id]: +e.target.value }))}>
              {i.options.map((o) => (
                <option key={o.label} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <Slider key={i.id} label={i.label} value={v[i.id]} min={i.min ?? 0} max={i.max ?? 1} step={i.step} unit={i.unit} log={i.log} onChange={(x) => setV((o) => ({ ...o, [i.id]: x }))} />
        ),
      )}
    </>
  );
}

/**
 * Generic "what-if" calculator authored entirely from lesson MDX:
 * sliders in, numbers / chart / bars out.
 */
export function FormulaLab({ title, inputs, compute }: { title: string; inputs: Inp[]; compute: (v: Record<string, number>) => FormulaResult }) {
  const [v, setV] = useState<Record<string, number>>(() => Object.fromEntries(inputs.map((i) => [i.id, i.value])));
  let res: FormulaResult;
  try {
    res = compute(v);
  } catch (e) {
    res = { warn: String(e) };
  }
  return (
    <LabFrame title={title}>
      <div className="labgrid">
        <div className="controls">
          <Inputs inputs={inputs} v={v} setV={setV} />
          <button onClick={() => setV(Object.fromEntries(inputs.map((i) => [i.id, i.value])))}>Reset values</button>
        </div>
        <div>
          {res.outputs && (
            <div className="stats">
              {res.outputs.map((o) => (
                <Stat key={o.label} label={o.label} tone={o.tone} value={<>{typeof o.value === "number" ? fmt(o.value, o.digits ?? 2) : o.value}{o.unit ? " " + o.unit : ""}</>} />
              ))}
            </div>
          )}
          {res.plot && <LineChart {...res.plot} />}
          {res.bars && <Bars items={res.bars} unit={res.barsUnit} />}
          {res.warn && <p className="warnline">⚠ {res.warn}</p>}
          {res.note && <p className="muted">{res.note}</p>}
        </div>
      </div>
    </LabFrame>
  );
}

/** Plot one or more functions with parameter sliders, an x-probe and optional derivative. */
export function FunctionPlotLab({
  title,
  fns,
  params = [],
  domain = [-5, 5],
  yDomain,
  probe = true,
  derivative = true,
  xLabel = "x",
  yLabel = "f(x)",
}: {
  title: string;
  fns: { name: string; f: (x: number, p: Record<string, number>) => number }[];
  params?: Inp[];
  domain?: [number, number];
  yDomain?: [number, number];
  probe?: boolean;
  derivative?: boolean;
  xLabel?: string;
  yLabel?: string;
}) {
  const [v, setV] = useState<Record<string, number>>(() => Object.fromEntries(params.map((i) => [i.id, i.value])));
  const [px, setPx] = useState((domain[0] + domain[1]) / 2 + (domain[1] - domain[0]) * 0.1);
  const [showD, setShowD] = useState(false);
  const [on, setOn] = useState<Record<string, boolean>>(() => Object.fromEntries(fns.map((f) => [f.name, true])));
  const xs = useMemo(() => linspace(domain[0], domain[1], 241), [domain[0], domain[1]]);
  const h = 1e-4;
  const visible = fns.filter((f) => on[f.name]);
  const COLS = ["var(--c-model)", "var(--c-data)", "var(--c-loss)", "var(--accent)", "#c9a227", "#d1453b"];
  const series: Series[] = visible.flatMap((f) => {
    const color = COLS[fns.indexOf(f) % COLS.length];
    const base: Series = { name: f.name, color, pts: xs.map((x) => [x, f.f(x, v)] as [number, number]) };
    if (!showD) return [base];
    return [base, { name: f.name + "′ (slope)", color, dashed: true, pts: xs.map((x) => [x, (f.f(x + h, v) - f.f(x - h, v)) / (2 * h)] as [number, number]) }];
  });
  return (
    <LabFrame title={title}>
      <div className="labgrid">
        <div>
          <LineChart series={series} xLabel={xLabel} yLabel={yLabel} yDomain={yDomain} vLines={probe ? [{ x: px }] : []} height={240} />
        </div>
        <div className="controls">
          {fns.length > 1 && (
            <div className="chips">
              {fns.map((f) => (
                <Toggle key={f.name} label={f.name} value={!!on[f.name]} onChange={(b) => setOn((o) => ({ ...o, [f.name]: b }))} />
              ))}
            </div>
          )}
          <Inputs inputs={params} v={v} setV={setV} />
          {probe && <Slider label={"probe " + xLabel} value={px} min={domain[0]} max={domain[1]} step={(domain[1] - domain[0]) / 200} onChange={setPx} />}
          {derivative && <Toggle label="Show derivative (slope)" value={showD} onChange={setShowD} />}
          {probe && (
            <table className="mini">
              <tbody>
                {visible.map((f) => (
                  <tr key={f.name}>
                    <td>{f.name}</td>
                    <td>f = {fmt(f.f(px, v), 3)}</td>
                    {derivative && <td>slope = {fmt((f.f(px + h, v) - f.f(px - h, v)) / (2 * h), 3)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </LabFrame>
  );
}

/** Persisted checklist for workflows, capstones and audits. */
export function ChecklistLab({ id, title, items, tag = "Checklist" }: { id: string; title: string; items: (string | { text: string; hint?: string })[]; tag?: string }) {
  const lesson = useLessonId();
  const { checks, setCheck } = useProgress();
  const norm = items.map((it) => (typeof it === "string" ? { text: it } : it));
  const key = (i: number) => `${lesson}:${id}:${i}`;
  const done = norm.filter((_, i) => checks[key(i)]).length;
  return (
    <LabFrame title={title} tag={tag}>
      <div className="progressbar" aria-label={`${done} of ${norm.length} done`}>
        <span style={{ width: `${(done / norm.length) * 100}%` }} />
      </div>
      <p className="muted">
        {done} of {norm.length} done. Saved on this device.
      </p>
      <ul className="checklist">
        {norm.map((it, i) => (
          <li key={i} className={checks[key(i)] ? "done" : ""}>
            <label>
              <input type="checkbox" checked={!!checks[key(i)]} onChange={(e) => setCheck(key(i), e.target.checked)} /> {it.text}
            </label>
            {it.hint && <small className="muted"> {it.hint}</small>}
          </li>
        ))}
      </ul>
    </LabFrame>
  );
}

/** Interactive comparison table with sortable, filterable rows. */
export function CompareLab({ title, columns, rows }: { title: string; columns: string[]; rows: string[][] }) {
  const [q, setQ] = useState("");
  const [sortCol, setSortCol] = useState(0);
  const shown = rows.filter((r) => r.join(" ").toLowerCase().includes(q.toLowerCase())).sort((a, b) => a[sortCol].localeCompare(b[sortCol]));
  return (
    <LabFrame title={title} tag="Compare">
      <input className="filter" placeholder="Filter rows…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter rows" />
      <div className="tablewrap">
        <table className="compare">
          <thead>
            <tr>
              {columns.map((c, i) => (
                <th key={c} onClick={() => setSortCol(i)} className={sortCol === i ? "sorted" : ""}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i}>
                {r.map((c, j) => (
                  <td key={j}>{c}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </LabFrame>
  );
}
