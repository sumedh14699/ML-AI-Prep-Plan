import { useMemo, useState } from "react";
import { rng, gauss, fmt, range, linspace, mean, std } from "../../lib/rng";
import { LineChart } from "../ui/Chart";
import { LabFrame, Slider, Select, Stat } from "../ui/Controls";

/* ================= Hand-written rule vs learned threshold ================= */
export function RuleVsLearnedLab() {
  const [drift, setDrift] = useState(0);
  const base = useMemo(() => { const r = rng(2); return range(160).map((i) => ({ z: gauss(r), y: i % 2 })); }, []);
  const data = base.map((p) => ({ x: (p.y ? 7 : 3) + p.z + drift, y: p.y }));
  const acc = (t: number) => mean(data.map((p) => ((p.x > t ? 1 : 0) === p.y ? 1 : 0)));
  const sweep = linspace(-2, 14, 161);
  const learned = sweep.reduce((b, t) => (acc(t) > acc(b) ? t : b), 0);
  const rule = 5;
  return (
    <LabFrame title="Hand-written rule vs learned rule when the world drifts">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Drift: the sensor reads this much higher than when the rule was written" value={drift} min={-3} max={4} step={0.1} onChange={setDrift} />
        </div>
        <div>
          <LineChart height={200} xLabel="sensor value" yDomain={[0, 1]} series={[{ name: "normal", pts: data.filter((p) => !p.y).map((p) => [p.x, 0.25] as [number, number]), color: "#2f6fed", dots: true, width: 0 }, { name: "fault", pts: data.filter((p) => p.y).map((p) => [p.x, 0.75] as [number, number]), color: "#e76f51", dots: true, width: 0 }]} vLines={[{ x: rule, label: "hand rule: > 5" }, { x: learned, label: "learned", color: "var(--c-data)" }]} />
          <div className="stats">
            <Stat label="Hand-written rule accuracy" value={fmt(acc(rule) * 100, 0) + "%"} tone={acc(rule) > 0.9 ? "ok" : "bad"} />
            <Stat label="Re-learned threshold accuracy" value={fmt(acc(learned) * 100, 0) + "%"} tone="ok" />
            <Stat label="Learned threshold" value={fmt(learned, 1)} />
          </div>
          <p className="muted small">A programmer picks "faulty if above 5" from today's data. When the sensor is replaced, recalibrated or the season changes, the rule quietly goes wrong. A learned threshold is just the best cut for the data it was trained on, so it adapts when you retrain, but only if you notice the drift and have fresh labelled data.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Perceptron on logic gates ================= */
const GATES: Record<string, number[]> = { AND: [0, 0, 0, 1], OR: [0, 1, 1, 1], NAND: [1, 1, 1, 0], XOR: [0, 1, 1, 0] };
const INPUTS = [[0, 0], [0, 1], [1, 0], [1, 1]];
export function GateLearnLab() {
  const [gate, setGate] = useState("AND");
  const [lr, setLr] = useState(0.5);
  const [epochs, setEpochs] = useState(10);
  const target = GATES[gate];
  const trace = useMemo(() => {
    let w = [0, 0], b = 0;
    const errs: number[] = [];
    const states = [{ w: [...w], b }];
    for (let e = 0; e < 40; e++) {
      let n = 0;
      INPUTS.forEach((x, i) => { const out = w[0] * x[0] + w[1] * x[1] + b > 0 ? 1 : 0; const d = target[i] - out; if (d) { w = [w[0] + lr * d * x[0], w[1] + lr * d * x[1]]; b += lr * d; n++; } });
      errs.push(n);
      states.push({ w: [...w], b });
    }
    return { errs, states };
  }, [gate, lr]);
  const st = trace.states[epochs];
  const out = INPUTS.map((x) => (st.w[0] * x[0] + st.w[1] * x[1] + st.b > 0 ? 1 : 0));
  const correct = out.filter((o, i) => o === target[i]).length;
  const doneAt = trace.errs.findIndex((e) => e === 0);
  return (
    <LabFrame title="Train a perceptron on a logic gate: some gates can never be learned">
      <div className="labgrid">
        <div className="controls">
          <Select label="Gate to learn" value={gate} options={Object.keys(GATES)} onChange={setGate} />
          <Slider label="Learning rate" value={lr} min={0.1} max={1} step={0.1} onChange={setLr} />
          <Slider label="Epochs trained" value={epochs} min={0} max={40} step={1} onChange={setEpochs} />
        </div>
        <div>
          <table className="datatable" style={{ width: "100%", fontFamily: "monospace" }}>
            <thead><tr><th>x1</th><th>x2</th><th>target</th><th>perceptron says</th></tr></thead>
            <tbody>{INPUTS.map((x, i) => <tr key={i}><td align="center">{x[0]}</td><td align="center">{x[1]}</td><td align="center">{target[i]}</td><td align="center" style={{ color: out[i] === target[i] ? "#2a9d8f" : "#e76f51", fontWeight: 700 }}>{out[i]}</td></tr>)}</tbody>
          </table>
          <LineChart height={120} xLabel="epoch" yLabel="mistakes" yDomain={[0, 4]} series={[{ name: "mistakes per epoch", pts: trace.errs.map((e, i) => [i + 1, e] as [number, number]), color: "var(--c-loss)" }]} vLines={[{ x: epochs, label: "now" }]} />
          <div className="stats">
            <Stat label="Weights (w1, w2, bias)" value={`${fmt(st.w[0], 1)}, ${fmt(st.w[1], 1)}, ${fmt(st.b, 1)}`} />
            <Stat label="Correct rows" value={`${correct} / 4`} tone={correct === 4 ? "ok" : "warn"} />
            <Stat label="Learned perfectly after" value={doneAt >= 0 ? doneAt + " epochs" : "never"} tone={doneAt >= 0 ? "ok" : "bad"} />
          </div>
          <p className="muted small">AND, OR and NAND are learned in a handful of epochs because a single straight line can separate their 0s from their 1s. XOR cannot be split by any line, so the perceptron keeps changing its weights forever. That limitation is what motivated hidden layers, which can bend the boundary.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Byte-pair encoding, one merge at a time ================= */
const CORPUS: [string, number][] = [["low", 5], ["lower", 2], ["newest", 6], ["widest", 3], ["newer", 2]];
export function BPEMergeLab() {
  const [merges, setMerges] = useState(0);
  const { steps, words } = useMemo(() => {
    let w = CORPUS.map(([s, n]) => ({ t: [...s, "_"], n }));
    const steps: string[] = [];
    const all = [w.map((x) => ({ ...x, t: [...x.t] }))];
    for (let m = 0; m < 22; m++) {
      const cnt = new Map<string, number>();
      w.forEach(({ t, n }) => { for (let i = 0; i < t.length - 1; i++) cnt.set(t[i] + "\u0001" + t[i + 1], (cnt.get(t[i] + "\u0001" + t[i + 1]) ?? 0) + n); });
      if (!cnt.size) break;
      const [best, c] = [...cnt.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))[0];
      const [x, y] = best.split("\u0001");
      steps.push(`${x} + ${y}  →  ${x + y}   (seen ${c}×)`);
      w = w.map(({ t, n }) => { const o: string[] = []; for (let i = 0; i < t.length; i++) { if (t[i] === x && t[i + 1] === y) { o.push(x + y); i++; } else o.push(t[i]); } return { t: o, n }; });
      all.push(w.map((q) => ({ ...q, t: [...q.t] })));
    }
    return { steps, words: all };
  }, []);
  const cur = words[Math.min(merges, words.length - 1)];
  const vocab = new Set(cur.flatMap((w) => w.t));
  const total = cur.reduce((s, w) => s + w.n, 0);
  const avg = cur.reduce((s, w) => s + w.t.length * w.n, 0) / total;
  return (
    <LabFrame title="Byte-pair encoding: watch a vocabulary grow by merging frequent pairs">
      <div className="labgrid">
        <div className="controls">
          <Slider label="Merges applied" value={merges} min={0} max={steps.length} step={1} onChange={setMerges} />
          <ol className="muted small" style={{ paddingLeft: 18, margin: 0 }}>
            {steps.slice(0, merges).map((s, i) => <li key={i} style={{ fontFamily: "monospace" }}>{s}</li>)}
          </ol>
        </div>
        <div>
          <table className="datatable" style={{ width: "100%", fontFamily: "monospace" }}>
            <thead><tr><th align="left">word (count)</th><th align="left">tokens</th></tr></thead>
            <tbody>{CORPUS.map(([w, n], i) => <tr key={w}><td>{w} ({n})</td><td>{cur[i].t.map((t, k) => <span key={k} style={{ display: "inline-block", margin: "1px 2px", padding: "1px 5px", border: "1px solid var(--border, #ccc)", borderRadius: 4, background: t.length > 1 ? "color-mix(in srgb, #2f6fed 18%, transparent)" : "transparent" }}>{t}</span>)}</td></tr>)}</tbody>
          </table>
          <div className="stats">
            <Stat label="Vocabulary size" value={vocab.size} />
            <Stat label="Average tokens per word" value={fmt(avg, 2)} tone={avg < 3 ? "ok" : "warn"} />
          </div>
          <p className="muted small">Start with single characters (_ marks a word end). Each step finds the most frequent adjacent pair across the corpus and fuses it into one new token, so common endings like "est" become single tokens while rare words stay split into pieces. More merges mean shorter sequences but a bigger vocabulary table: the trade-off behind every LLM tokenizer.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Constraint-based model picker ================= */
type M = { n: string; types: string[]; minRows: number; explain: number; cost: number; labels: boolean; note: string };
const MODELS: M[] = [
  { n: "Logistic regression", types: ["tabular", "text"], minRows: 50, explain: 2, cost: 0, labels: true, note: "fast, readable, strong baseline" },
  { n: "Decision tree", types: ["tabular"], minRows: 50, explain: 2, cost: 0, labels: true, note: "rules you can print" },
  { n: "Random forest", types: ["tabular"], minRows: 200, explain: 1, cost: 1, labels: true, note: "robust default for tables" },
  { n: "Gradient boosting", types: ["tabular"], minRows: 300, explain: 1, cost: 1, labels: true, note: "usually the most accurate on tables" },
  { n: "kNN", types: ["tabular"], minRows: 100, explain: 1, cost: 1, labels: true, note: "no training, slow to predict at scale" },
  { n: "Fine-tuned pretrained CNN", types: ["images"], minRows: 100, explain: 0, cost: 2, labels: true, note: "best for small image sets" },
  { n: "CNN from scratch", types: ["images"], minRows: 20000, explain: 0, cost: 2, labels: true, note: "needs lots of images" },
  { n: "Fine-tuned small transformer", types: ["text"], minRows: 500, explain: 0, cost: 2, labels: true, note: "strong text understanding" },
  { n: "k-means / clustering", types: ["tabular", "images", "text"], minRows: 50, explain: 1, cost: 0, labels: false, note: "no labels needed, finds groups" },
];
export function ModelPickerLab() {
  const [type, setType] = useState("tabular");
  const [logRows, setLogRows] = useState(3);
  const [labels, setLabels] = useState("yes");
  const [explain, setExplain] = useState(1);
  const [cost, setCost] = useState(1);
  const rows = 10 ** logRows;
  const ranked = MODELS.map((m) => {
    const why: string[] = [];
    let ok = true;
    if (!m.types.includes(type)) { ok = false; why.push(`not for ${type}`); }
    if (labels === "no" && m.labels) { ok = false; why.push("needs labels"); }
    if (labels === "yes" && !m.labels) { ok = false; why.push("you have labels, use them"); }
    if (rows < m.minRows) { ok = false; why.push(`needs ≥ ${m.minRows} rows`); }
    if (m.explain < explain) { ok = false; why.push("less explainable than required"); }
    if (m.cost > cost) { ok = false; why.push("heavier than your compute budget"); }
    const score = ok ? 10 + m.explain * 0.5 - m.cost * 0.2 + (rows > m.minRows * 10 ? 0.5 : 0) : 0;
    return { m, ok, why, score };
  }).sort((a, b) => b.score - a.score);
  return (
    <LabFrame title="Which model family fits your constraints?">
      <div className="labgrid">
        <div className="controls">
          <Select label="Kind of data" value={type} options={["tabular", "images", "text"]} onChange={setType} />
          <Slider label="Labelled examples (log10)" value={logRows} min={1} max={6} step={0.1} onChange={setLogRows} />
          <Select label="Do you have labels?" value={labels} options={["yes", "no"]} onChange={setLabels} />
          <Slider label="Explanation required (0 none, 2 must be readable)" value={explain} min={0} max={2} step={1} onChange={setExplain} />
          <Slider label="Compute budget (0 laptop, 2 GPU ok)" value={cost} min={0} max={2} step={1} onChange={setCost} />
        </div>
        <div>
          <p className="muted small" style={{ margin: "0 0 4px" }}>{fmt(rows, 0)} examples</p>
          {ranked.map(({ m, ok, why }, i) => (
            <div key={m.n} style={{ margin: "4px 0", padding: "6px 10px", borderRadius: 8, border: ok ? "1px solid #2a9d8f" : "1px solid var(--border, #ddd)", opacity: ok ? 1 : 0.5 }}>
              <b>{ok && i === 0 ? "★ " : ""}{m.n}</b> <span className="muted small">{ok ? m.note : why.join("; ")}</span>
            </div>
          ))}
          <p className="muted small">This is a simplified rule of thumb, not a verdict: always start from the simplest model that fits, measure it against a baseline, and only move to a heavier family when the simple one is not good enough.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Citations only count if the chunk was retrieved ================= */
const CH = ["The pump runs for at most 20 seconds per cycle.", "After watering there is a one-hour cooldown.", "The default moisture threshold is 30 percent.", "Logs are sent over MQTT to the gateway.", "A manual override button stops the pump immediately."];
const ANS: [string, number | null][] = [
  ["The pump never runs longer than 20 seconds [1].", 0],
  ["After watering it waits an hour before starting again [2].", 1],
  ["It starts when soil moisture falls under 30 percent [3].", 2],
  ["Data is sent to the gateway over MQTT [4].", 3],
  ["You can also stop it from the phone app.", null],
];
export function CitationCoverageLab() {
  const [got, setGot] = useState<boolean[]>([true, true, true, true, true]);
  const status = ANS.map(([, c]) => (c === null ? "unsupported" : got[c] ? "grounded" : "missing"));
  const g = status.filter((s) => s === "grounded").length;
  return (
    <LabFrame title="Grounded answers: a citation is only as good as the chunk you retrieved">
      <div className="labgrid">
        <div className="controls">
          <p className="muted small" style={{ margin: 0 }}>Retrieved chunks (untick to simulate a retrieval miss):</p>
          {CH.map((c, i) => <label key={i} className="toggle" style={{ display: "block" }}><input type="checkbox" checked={got[i]} onChange={() => setGot((p) => p.map((v, k) => (k === i ? !v : v)))} /> [{i + 1}] {c}</label>)}
        </div>
        <div>
          {ANS.map(([t], i) => (
            <div key={i} style={{ margin: "4px 0", padding: "5px 9px", borderRadius: 6, background: status[i] === "grounded" ? "color-mix(in srgb, #2a9d8f 18%, transparent)" : "color-mix(in srgb, #e76f51 20%, transparent)" }}>
              {t} <b style={{ fontSize: 12 }}>{status[i] === "grounded" ? "✓ supported" : status[i] === "missing" ? "✗ cited chunk was not retrieved: likely hallucinated" : "✗ no citation: unsupported claim"}</b>
            </div>
          ))}
          <div className="stats">
            <Stat label="Grounded sentences" value={`${g} / ${ANS.length}`} tone={g === ANS.length ? "ok" : g >= 3 ? "warn" : "bad"} />
          </div>
          <p className="muted small">A model can write a fluent, confident sentence even when the chunk that would justify it is missing. A grounded assistant checks each claim against the retrieved text and either cites it or declines. The last sentence has no source at all, which is exactly what a faithfulness check should flag.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= How many seeds before you may claim an improvement? ================= */
const TQ = [0, 12.71, 4.3, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.2, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.1, 2.09, 2.09];
export function ReplicationLab() {
  const [delta, setDelta] = useState(0.3);
  const [n, setN] = useState(3);
  const [seed, setSeed] = useState(1);
  const sims = useMemo(() => {
    const r = rng(seed * 101 + n);
    return range(400).map(() => { const d = range(n).map(() => delta + gauss(r) * Math.SQRT2); const m = mean(d); const se = n > 1 ? std(d) * Math.sqrt(n / (n - 1)) / Math.sqrt(n) : Infinity; const t = TQ[Math.min(n, 20)] || 2.09; return { m, claim: n > 1 && m - t * se > 0 }; });
  }, [delta, n, seed]);
  const claims = sims.filter((s) => s.claim);
  const hist = linspace(-3, 4, 36).map((c, i, a) => { const w = a[1] - a[0]; return [c, sims.filter((s) => s.m >= c - w / 2 && s.m < c + w / 2).length] as [number, number]; });
  return (
    <LabFrame title="400 repeated experiments: how often does a 'win' appear, and is it real?" actions={<button className="btn small" onClick={() => setSeed((s) => s + 1)}>Re-run</button>}>
      <div className="labgrid">
        <div className="controls">
          <Slider label="True improvement (in units of run-to-run noise)" value={delta} min={0} max={1.5} step={0.05} onChange={setDelta} />
          <Slider label="Seeds per method" value={n} min={1} max={20} step={1} onChange={setN} />
        </div>
        <div>
          <LineChart height={190} xLabel="measured difference (B − A)" yLabel="experiments" series={[{ name: "outcomes", pts: hist, color: "var(--c-model)" }]} vLines={[{ x: 0, label: "no change", color: "var(--muted)" }, { x: delta, label: "truth", color: "var(--c-data)" }]} />
          <div className="stats">
            <Stat label="Experiments claiming a significant win" value={fmt((claims.length / sims.length) * 100, 0) + "%"} tone={delta === 0 ? (claims.length / sims.length > 0.08 ? "bad" : "ok") : claims.length / sims.length > 0.7 ? "ok" : "warn"} />
            <Stat label="Average claimed gain" value={claims.length ? fmt(mean(claims.map((s) => s.m)), 2) : "n/a"} tone={claims.length && mean(claims.map((s) => s.m)) > delta * 1.3 ? "warn" : "ok"} />
            <Stat label="Truth" value={fmt(delta, 2)} />
          </div>
          <p className="muted small">With one or two seeds the measured difference swings wildly around the truth, so a single lucky run looks like a breakthrough. Set the true improvement to 0 and watch: with few seeds you still sometimes "win". Also, among experiments that do clear the bar, the average claimed gain exceeds the truth (the winner's curse). Report several seeds, the spread, and an ablation.</p>
        </div>
      </div>
    </LabFrame>
  );
}
