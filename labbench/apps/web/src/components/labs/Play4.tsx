import { useEffect, useMemo, useRef, useState } from "react";
import { makeData, split, accuracy, type P } from "../../lib/datasets";
import { MLP } from "../../lib/nn";
import { LogReg, knn, buildTree, predictTree, type FeatSet } from "../../lib/classic";
import { rng, gauss, fmt, range, mean, sigmoid, clamp } from "../../lib/rng";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, useLoop } from "../ui/Controls";

/* ================= Early stopping and regularization on noisy data ================= */
export function EarlyStopLab() {
  const [hidden, setHidden] = useState(24);
  const [l2, setL2] = useState(0);
  const [nTrain, setNTrain] = useState(40);
  const [noise, setNoise] = useState(0.35);
  const [patience, setPatience] = useState(20);
  const sim = useMemo(() => {
    const D = makeData("moons", nTrain + 300, noise, 5);
    const train = D.slice(0, nTrain),
      val = D.slice(nTrain);
    const m = new MLP([2, hidden, hidden, 1], "tanh", "sigmoid", 3);
    const X = train.map((p) => [p.x, p.y]),
      Y = train.map((p) => p.c);
    const ce = (pts: P[]) => mean(pts.map((p) => {
      const a = clamp(m.predict([p.x, p.y]), 1e-6, 1 - 1e-6);
      return -(p.c * Math.log(a) + (1 - p.c) * Math.log(1 - a));
    }));
    const tr: [number, number][] = [],
      va: [number, number][] = [];
    const accs: number[] = [];
    for (let e = 0; e <= 300; e++) {
      if (e % 5 === 0) {
        tr.push([e, ce(train)]);
        va.push([e, ce(val)]);
        accs.push(accuracy(val, (x, y) => m.predict([x, y])));
      }
      m.train(X, Y, 0.02, "adam", l2);
    }
    let best = 0;
    va.forEach((v, i) => { if (v[1] < va[best][1]) best = i; });
    let stop = va.length - 1,
      since = 0,
      bestSoFar = 0;
    for (let i = 1; i < va.length; i++) {
      if (va[i][1] < va[bestSoFar][1]) { bestSoFar = i; since = 0; } else since += 5;
      if (since >= patience) { stop = i; break; }
    }
    return { tr, va, best, stop, bestSoFar, accs };
  }, [hidden, l2, nTrain, noise, patience]);
  const at = (i: number) => sim.va[i][0];
  return (
    <LabFrame title="Watch overfitting happen, then stop it">
      <div className="labgrid">
        <LineChart
          series={[{ name: "training loss", pts: sim.tr }, { name: "validation loss", pts: sim.va, color: "var(--c-model)" }]}
          vLines={[{ x: at(sim.best), label: "best epoch" }, { x: at(sim.stop), label: "early stop", color: "var(--ok)" }]}
          xLabel="epoch"
          yLabel="loss"
          height={240}
        />
        <div className="controls">
          <Slider label="Hidden units per layer" value={hidden} min={2} max={48} step={1} onChange={setHidden} />
          <Slider label="Training examples" value={nTrain} min={15} max={200} step={5} onChange={setNTrain} />
          <Slider label="Label/feature noise" value={noise} min={0.05} max={0.6} step={0.01} onChange={setNoise} />
          <Slider label="L2 weight decay" value={l2} min={0} max={0.02} step={0.0005} onChange={setL2} />
          <Slider label="Early-stopping patience" value={patience} min={5} max={100} step={5} unit="epochs" onChange={setPatience} />
          <div className="stats">
            <Stat label="Validation loss: best" value={fmt(sim.va[sim.best][1], 3)} tone="ok" />
            <Stat label="Validation loss: epoch 300" value={fmt(sim.va[sim.va.length - 1][1], 3)} tone={sim.va[sim.va.length - 1][1] > sim.va[sim.best][1] * 1.15 ? "bad" : "ok"} />
            <Stat label="Val accuracy at early stop" value={(sim.accs[sim.stop] * 100).toFixed(1) + "%"} />
          </div>
          <p className="muted small">With few examples and many units, training loss keeps falling while validation loss turns upward: memorisation. Early stopping keeps the checkpoint near the best epoch. Raise L2 or add data and the gap shrinks.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Transformer parameter counter ================= */
const PRESETS: Record<string, { L: number; d: number; h: number; kv: number; ff: number; V: number; ctx: number; glu: boolean; tied: boolean; learnedPos: boolean }> = {
  "GPT-2 small": { L: 12, d: 768, h: 12, kv: 12, ff: 3072, V: 50257, ctx: 1024, glu: false, tied: true, learnedPos: true },
  "Llama-3 8B": { L: 32, d: 4096, h: 32, kv: 8, ff: 14336, V: 128256, ctx: 8192, glu: true, tied: false, learnedPos: false },
  "Tiny (your laptop)": { L: 6, d: 384, h: 6, kv: 6, ff: 1536, V: 32000, ctx: 512, glu: false, tied: true, learnedPos: true },
};
export function ParamCounterLab() {
  const [preset, setPreset] = useState("GPT-2 small");
  const [c, setC] = useState(PRESETS["GPT-2 small"]);
  const set = (k: keyof typeof c, v: number | boolean) => setC({ ...c, [k]: v });
  const hd = c.d / c.h;
  const emb = c.V * c.d;
  const out = c.tied ? 0 : c.V * c.d;
  const pos = c.learnedPos ? c.ctx * c.d : 0;
  const attn = c.d * c.d + 2 * c.d * c.kv * hd + c.d * c.d;
  const mlp = (c.glu ? 3 : 2) * c.d * c.ff;
  const norms = 2 * c.d;
  const perLayer = attn + mlp + norms;
  const total = emb + out + pos + c.L * perLayer + c.d;
  const kvPerTok = 2 * c.L * c.kv * hd * 2; // bytes fp16
  return (
    <LabFrame title="How many parameters does a transformer have?">
      <div className="labgrid">
        <div className="controls">
          <Select label="Preset" value={preset} options={Object.keys(PRESETS)} onChange={(p) => { setPreset(p); setC(PRESETS[p]); }} />
          <Slider label="Layers" value={c.L} min={2} max={96} step={1} onChange={(v) => set("L", v)} />
          <Slider label="Width d_model" value={c.d} min={128} max={8192} step={128} onChange={(v) => set("d", v)} />
          <Slider label="Attention heads" value={c.h} min={1} max={64} step={1} onChange={(v) => set("h", v)} />
          <Slider label="KV heads (grouped-query)" value={Math.min(c.kv, c.h)} min={1} max={c.h} step={1} onChange={(v) => set("kv", v)} />
          <Slider label="MLP width" value={c.ff} min={256} max={32768} step={256} onChange={(v) => set("ff", v)} />
          <Slider label="Vocabulary" value={c.V} min={1000} max={200000} step={1000} onChange={(v) => set("V", v)} />
          <Toggle label="Gated MLP (SwiGLU, 3 matrices)" value={c.glu} onChange={(v) => set("glu", v)} />
          <Toggle label="Output layer shares the embedding matrix" value={c.tied} onChange={(v) => set("tied", v)} />
        </div>
        <div>
          <div className="stats">
            <Stat label="Total parameters" value={fmt(total / 1e9, total > 1e9 ? 2 : 3) + " B"} />
            <Stat label="Weights in fp16" value={fmt((total * 2) / 1e9, 1) + " GB"} />
            <Stat label="Weights in 4-bit" value={fmt((total * 0.5) / 1e9, 1) + " GB"} tone="ok" />
            <Stat label="KV cache per token" value={fmt(kvPerTok / 1024, 0) + " KB"} />
            <Stat label="Training FLOPs per token" value={fmt((6 * total) / 1e9, 1) + " GFLOP"} />
          </div>
          <Bars
            items={[
              { label: "embedding", value: emb },
              { label: "attention (all layers)", value: c.L * attn, color: "var(--c-model)" },
              { label: "MLP (all layers)", value: c.L * mlp, color: "var(--c-data)" },
              { label: "output + position + norms", value: out + pos + c.L * norms + c.d, color: "var(--muted)" },
            ]}
            digits={0}
          />
          <p className="muted small">Check the presets: GPT-2 small comes to ≈124 M and Llama-3 8B to ≈8.0 B, matching the published sizes. About two thirds of a model's weights sit in the MLPs. Cut KV heads to see the KV cache shrink without touching the rest.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Training word embeddings live (skip-gram with negative sampling) ================= */
const GROUPS = [
  { name: "animals", words: ["cat", "dog", "mouse", "fox"], ctx: ["chases", "barks", "furry", "pet"], color: "#e76f51" },
  { name: "food", words: ["bread", "rice", "soup", "apple"], ctx: ["eat", "cook", "tasty", "meal"], color: "#2a9d8f" },
  { name: "tech", words: ["sensor", "motor", "relay", "board"], ctx: ["wire", "power", "volts", "solder"], color: "#2f6fed" },
];
export function EmbeddingTrainLab() {
  const toks = GROUPS.flatMap((g) => [...g.words, ...g.ctx]);
  const gid = (i: number) => Math.floor(i / 8);
  const [lr, setLr] = useState(0.15);
  const [running, setRunning] = useState(false);
  const [, force] = useState(0);
  const st = useRef({ W: [] as number[][], C: [] as number[][], steps: 0, r: rng(2) });
  const reset = () => {
    const r = rng(2);
    st.current = { W: toks.map(() => [gauss(r) * 0.1, gauss(r) * 0.1]), C: toks.map(() => [gauss(r) * 0.1, gauss(r) * 0.1]), steps: 0, r };
    force((v) => v + 1);
  };
  useEffect(reset, []);
  const stepN = (n: number) => {
    const s = st.current;
    for (let k = 0; k < n; k++) {
      const g = Math.floor(s.r() * 3);
      const w = g * 8 + Math.floor(s.r() * 4);
      const c = g * 8 + 4 + Math.floor(s.r() * 4);
      const upd = (ci: number, label: number) => {
        const dot = s.W[w][0] * s.C[ci][0] + s.W[w][1] * s.C[ci][1];
        const gr = sigmoid(dot) - label;
        for (let d = 0; d < 2; d++) {
          const gw = gr * s.C[ci][d],
            gc = gr * s.W[w][d];
          s.W[w][d] -= lr * gw;
          s.C[ci][d] -= lr * gc;
        }
      };
      upd(c, 1);
      for (let q = 0; q < 3; q++) {
        let neg = Math.floor(s.r() * toks.length);
        if (gid(neg) === g || neg % 8 < 4) neg = ((g + 1 + Math.floor(s.r() * 2)) % 3) * 8 + 4 + Math.floor(s.r() * 4);
        upd(neg, 0);
      }
      s.steps++;
    }
    force((v) => v + 1);
  };
  useLoop(running, () => stepN(40), 20);
  const s = st.current;
  const pts = s.W.map((w, i) => ({ i, x: w[0], y: w[1] })).filter((p) => p.i % 8 < 4);
  const ext = Math.max(0.5, ...pts.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y)))) * 1.15;
  const cos = (a: number[], b: number[]) => (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(...a) * Math.hypot(...b) || 1);
  const within = mean(pts.flatMap((p) => pts.filter((q) => q.i < p.i && gid(q.i) === gid(p.i)).map((q) => cos(s.W[p.i], s.W[q.i]))));
  const across = mean(pts.flatMap((p) => pts.filter((q) => q.i < p.i && gid(q.i) !== gid(p.i)).map((q) => cos(s.W[p.i], s.W[q.i]))));
  return (
    <LabFrame title="Train word vectors from scratch: meaning emerges from context">
      <div className="labgrid">
        <svg viewBox={`${-ext} ${-ext} ${2 * ext} ${2 * ext}`} className="embsvg" aria-label="2D word embeddings">
          <line x1={-ext} x2={ext} y1={0} y2={0} className="axis" />
          <line y1={-ext} y2={ext} x1={0} x2={0} className="axis" />
          {pts.map((p) => (
            <g key={p.i}>
              <circle cx={p.x} cy={-p.y} r={ext * 0.035} fill={GROUPS[gid(p.i)].color} />
              <text x={p.x + ext * 0.05} y={-p.y + ext * 0.02} fontSize={ext * 0.075} fill="var(--fg)">
                {toks[p.i]}
              </text>
            </g>
          ))}
        </svg>
        <div className="controls">
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>{running ? "⏸ Pause" : "▶ Train"}</button>
            <button onClick={() => stepN(200)}>+200 steps</button>
            <button onClick={() => { setRunning(false); reset(); }}>Reset</button>
          </div>
          <Slider label="Learning rate" value={lr} min={0.01} max={0.8} step={0.01} onChange={setLr} />
          <div className="stats">
            <Stat label="Training steps" value={s.steps} />
            <Stat label="Similarity, same group" value={fmt(within, 2)} tone={within > 0.6 ? "ok" : undefined} />
            <Stat label="Similarity, different group" value={fmt(across, 2)} />
          </div>
          <p className="muted small">Words start as random points. The only training signal: a word and a context word that really occur together (cat–chases) should have a high dot product, random pairs a low one. Nobody tells the model that cat and dog are both animals; it falls out of shared contexts. The 2D plot shows words only; the 12 context words are trained too.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Loss surface with gradient descent paths ================= */
export function LossSurfaceLab() {
  const [lr, setLr] = useState(0.02);
  const [mom, setMom] = useState(0);
  const [start, setStart] = useState<[number, number]>([-0.5, 5.5]);
  const [steps, setSteps] = useState(60);
  const data = useMemo(() => {
    const r = rng(4);
    return range(25).map((i) => {
      const x = (i / 24) * 10;
      return { x, y: 2 * x + 1 + gauss(r) * 1.2 };
    });
  }, []);
  const loss = (m: number, b: number) => mean(data.map((p) => (m * p.x + b - p.y) ** 2));
  const path = useMemo(() => {
    let [m, b] = start,
      vm = 0,
      vb = 0;
    const out: [number, number, number][] = [[m, b, loss(m, b)]];
    for (let i = 0; i < steps; i++) {
      const gm = mean(data.map((p) => 2 * (m * p.x + b - p.y) * p.x)),
        gb = mean(data.map((p) => 2 * (m * p.x + b - p.y)));
      vm = mom * vm + gm;
      vb = mom * vb + gb;
      m -= lr * vm;
      b -= lr * vb;
      if (!isFinite(m) || Math.abs(m) > 1e4 || Math.abs(b) > 1e4) break;
      out.push([m, b, loss(m, b)]);
    }
    return out;
  }, [lr, mom, start, steps]);
  const ref = useRef<HTMLCanvasElement>(null);
  const S = 340,
    M0 = -1,
    M1 = 5,
    B0 = -3,
    B1 = 8;
  const toPx = (m: number, b: number): [number, number] => [((m - M0) / (M1 - M0)) * S, (1 - (b - B0) / (B1 - B0)) * S];
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const n = 70;
    const vals: number[] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) vals.push(loss(M0 + ((i + 0.5) / n) * (M1 - M0), B1 - ((j + 0.5) / n) * (B1 - B0)));
    vals.forEach((v, k) => {
      const t = Math.min(1, Math.log1p(v) / Math.log1p(400));
      ctx.fillStyle = `hsl(${220 - t * 190},60%,${90 - t * 45}%)`;
      ctx.fillRect(((k % n) * S) / n, (Math.floor(k / n) * S) / n, S / n + 1, S / n + 1);
    });
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 2;
    ctx.beginPath();
    path.forEach(([m, b], i) => {
      const [x, y] = toPx(m, b);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
    path.forEach(([m, b], i) => {
      if (i % 5 && i !== path.length - 1) return;
      const [x, y] = toPx(m, b);
      ctx.fillStyle = i === path.length - 1 ? "#e76f51" : "#fff";
      ctx.beginPath();
      ctx.arc(x, y, i === path.length - 1 ? 5 : 3, 0, 7);
      ctx.fill();
      ctx.stroke();
    });
    const [tx, ty] = toPx(2, 1);
    ctx.fillStyle = "#2d9a4b";
    ctx.fillRect(tx - 4, ty - 4, 8, 8);
  }, [path]);
  const last = path[path.length - 1];
  const diverged = !isFinite(last[2]) || last[2] > path[0][2] * 5;
  return (
    <LabFrame title="Walk downhill on the loss surface of a line fit">
      <div className="labgrid">
        <div>
          <canvas
            ref={ref}
            width={S}
            height={S}
            className="plotcanvas"
            style={{ cursor: "crosshair" }}
            onClick={(e) => {
              const r = (e.target as HTMLCanvasElement).getBoundingClientRect();
              setStart([M0 + ((e.clientX - r.left) / r.width) * (M1 - M0), B1 - ((e.clientY - r.top) / r.height) * (B1 - B0)]);
            }}
            aria-label="Loss surface over slope and intercept; click to choose a starting point"
          />
          <p className="muted small">Axes: slope m (→) and intercept b (↑). Colour = loss (blue low). Green square = the best line. Click to start anywhere.</p>
        </div>
        <div className="controls">
          <Slider label="Learning rate" value={lr} min={0.0005} max={0.08} log onChange={setLr} />
          <Slider label="Momentum" value={mom} min={0} max={0.95} step={0.05} onChange={setMom} />
          <Slider label="Steps" value={steps} min={5} max={300} step={5} onChange={setSteps} />
          <LineChart series={[{ name: "loss per step", pts: path.map((p, i) => [i, Math.min(p[2], 400)] as [number, number]) }]} xLabel="step" yLabel="loss" logY height={140} />
          <div className="stats">
            <Stat label="End point (m, b)" value={`${fmt(last[0])}, ${fmt(last[1])}`} />
            <Stat label="Final loss" value={fmt(last[2], 2)} tone={diverged ? "bad" : "ok"} />
          </div>
          <p className="muted small">The valley is long and narrow because the slope matters much more than the intercept, so plain gradient descent zig-zags across it and creeps along. Add momentum to speed up the crawl; push the learning rate near 0.08 and the path overshoots and diverges.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Learning curves: more data or a better model? ================= */
type Mod = "logistic (linear)" | "logistic + squares" | "kNN k=1" | "kNN k=15" | "tree depth 3" | "tree depth ∞";
export function LearningCurveLab() {
  const [model, setModel] = useState<Mod>("tree depth ∞");
  const [noise, setNoise] = useState(0.3);
  const sizes = [10, 20, 40, 80, 160, 320];
  const curves = useMemo(() => {
    const all = makeData("moons", 800, noise, 12);
    const val = all.slice(400);
    const pool = all.slice(0, 400);
    const fitPredict = (tr: P[]): ((x: number, y: number) => number) => {
      if (model.startsWith("logistic")) {
        const f: FeatSet = model === "logistic + squares" ? { sq: true, cross: true } : {};
        const m = new LogReg(f);
        for (let i = 0; i < 250; i++) m.step(tr, 0.8, 0);
        return (x, y) => m.prob(x, y);
      }
      if (model.startsWith("kNN")) {
        const k = model === "kNN k=1" ? 1 : 15;
        return (x, y) => knn(tr, x, y, k).p;
      }
      const t = buildTree(tr, model === "tree depth 3" ? 3 : 30, 1);
      return (x, y) => predictTree(t, x, y);
    };
    return sizes.map((n) => {
      const tr = pool.slice(0, n);
      const f = fitPredict(tr);
      return { n, train: accuracy(tr, f), val: accuracy(val, f) };
    });
  }, [model, noise]);
  const last = curves[curves.length - 1];
  const gap = last.train - last.val;
  const diag = last.val < 0.88 && gap < 0.08 ? "High bias (underfitting): both curves are low and close. More data will not help; use a more flexible model or better features." : gap > 0.1 ? "High variance (overfitting): training is far above validation. More data, regularisation or a simpler model should help." : "Looks healthy: curves are close and high.";
  return (
    <LabFrame title="Learning curves: diagnose bias vs variance">
      <div className="labgrid">
        <LineChart
          series={[
            { name: "training accuracy", pts: curves.map((c) => [Math.log2(c.n), c.train] as [number, number]) },
            { name: "validation accuracy", pts: curves.map((c) => [Math.log2(c.n), c.val] as [number, number]), color: "var(--c-model)" },
          ]}
          xLabel="log2(training examples)"
          yLabel="accuracy"
          yDomain={[0.5, 1.02]}
          height={230}
        />
        <div className="controls">
          <Select label="Model" value={model} options={["logistic (linear)", "logistic + squares", "kNN k=1", "kNN k=15", "tree depth 3", "tree depth ∞"] as Mod[]} onChange={setModel} />
          <Slider label="Noise in the data" value={noise} min={0.05} max={0.5} step={0.01} onChange={setNoise} />
          <div className="stats">
            <Stat label="Train at 320" value={(last.train * 100).toFixed(1) + "%"} />
            <Stat label="Validation at 320" value={(last.val * 100).toFixed(1) + "%"} />
            <Stat label="Gap" value={(gap * 100).toFixed(1) + " pts"} tone={gap > 0.1 ? "bad" : "ok"} />
          </div>
          <p className="small">{diag}</p>
          <p className="muted small">Compare "logistic (linear)" (bias) with "tree depth ∞" or "kNN k=1" (variance), then try the models in between. This is the quickest way to decide whether to collect data or change the model.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Prompt linter ================= */
const WEAK = "Summarize this ticket.";
const STRONG = `You are a support triage assistant for a greenhouse device company.

Task: read the ticket between triple quotes and classify it.
Reply ONLY with JSON: {"category": "hardware|connectivity|plants|billing", "urgent": true|false}

Example:
Ticket: """Pump runs non-stop"""
Answer: {"category": "hardware", "urgent": true}

Rules: do not add explanations. If the ticket is unclear, use category "plants" with urgent false and say nothing else.

Ticket: """{{ticket}}"""`;
const CHECKS: { id: string; label: string; test: (p: string) => boolean; fix: string }[] = [
  { id: "role", label: "Gives the model a role or audience", test: (p) => /you are|act as|as a(n)? /i.test(p), fix: "You are a support triage assistant for a greenhouse device company." },
  { id: "task", label: "States one clear task", test: (p) => /\b(classify|extract|summari[sz]e|translate|write|answer|list|rewrite|decide|task:)/i.test(p), fix: "Task: classify the ticket below." },
  { id: "format", label: "Specifies the output format", test: (p) => /(json|bullet|table|one word|exactly|format|csv|yaml|reply only)/i.test(p), fix: 'Reply ONLY with JSON: {"category": "...", "urgent": true|false}' },
  { id: "example", label: "Includes at least one example", test: (p) => /example|e\.g\.|input:|ticket:.*\n.*answer:/i.test(p), fix: 'Example:\nTicket: """Pump runs non-stop"""\nAnswer: {"category": "hardware", "urgent": true}' },
  { id: "delim", label: "Separates untrusted data with delimiters", test: (p) => /("""|```|<[a-z_]+>|---|\{\{)/i.test(p), fix: 'Ticket: """{{ticket}}"""' },
  { id: "rules", label: "Adds constraints (what not to do)", test: (p) => /(do not|don't|never|only|must|at most|no more than)/i.test(p), fix: "Rules: do not add explanations." },
  { id: "unsure", label: "Says what to do when unsure", test: (p) => /(if (the )?(ticket|input|answer|you).*(unclear|unsure|not sure|missing|not in)|don't know|do not know|cannot)/i.test(p), fix: 'If the ticket is unclear, use category "plants" with urgent false.' },
];
export function PromptLinterLab() {
  const [p, setP] = useState(WEAK);
  const results = CHECKS.map((c) => ({ ...c, ok: c.test(p) }));
  const score = results.filter((r) => r.ok).length;
  const tokens = Math.round(p.length / 4);
  return (
    <LabFrame title="Prompt linter: what is your prompt missing?" tag="Offline tool">
      <div className="row">
        <button onClick={() => setP(WEAK)}>Weak prompt</button>
        <button onClick={() => setP(STRONG)}>Strong prompt</button>
        <button onClick={() => setP("")}>Clear</button>
      </div>
      <div className="labgrid">
        <textarea rows={14} value={p} onChange={(e) => setP(e.target.value)} aria-label="Your prompt" placeholder="Write or paste a prompt…" />
        <div>
          <div className="stats">
            <Stat label="Checks passed" value={`${score} / ${CHECKS.length}`} tone={score >= 6 ? "ok" : score >= 4 ? "warn" : "bad"} />
            <Stat label="Approx. tokens" value={tokens} />
          </div>
          <ul className="checklist">
            {results.map((r) => (
              <li key={r.id} className={r.ok ? "done" : ""}>
                <span>{r.ok ? "✅" : "⬜"} {r.label}</span>
                {!r.ok && (
                  <button className="link" onClick={() => setP((x) => (x.trim() ? x.trimEnd() + "\n\n" : "") + r.fix)}>
                    add
                  </button>
                )}
              </li>
            ))}
          </ul>
          <p className="muted small">A rule-based checklist, not a judge of quality. It spots missing ingredients; only a test set tells you whether the prompt works. Click "add" next to a missing item to append a starter line, then edit it.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Tool-call validator ================= */
const TOOL_SCHEMAS = {
  set_pump: { desc: "Run the pump", args: { seconds: { type: "integer", min: 1, max: 20 } }, required: ["seconds"] },
  read_sensor: { desc: "Read a sensor", args: { name: { type: "string", enum: ["soil", "temperature", "humidity"] } }, required: ["name"] },
  send_alert: { desc: "Notify the owner", args: { message: { type: "string", maxLength: 140 } }, required: ["message"] },
} as const;
const SAMPLES: Record<string, string> = {
  "valid pump call": '{"name": "set_pump", "arguments": {"seconds": 10}}',
  "out-of-range value": '{"name": "set_pump", "arguments": {"seconds": 600}}',
  "wrong type": '{"name": "set_pump", "arguments": {"seconds": "ten"}}',
  "unknown tool": '{"name": "delete_files", "arguments": {"path": "/"}}',
  "extra argument": '{"name": "read_sensor", "arguments": {"name": "soil", "shell": "rm -rf /"}}',
  "bad enum": '{"name": "read_sensor", "arguments": {"name": "battery"}}',
  "missing argument": '{"name": "send_alert", "arguments": {}}',
  "not JSON": "Sure! I will run the pump for 10 seconds.",
};
export function ToolSchemaLab() {
  const [txt, setTxt] = useState(SAMPLES["valid pump call"]);
  const issues: string[] = [];
  let call: any = null;
  try {
    call = JSON.parse(txt);
  } catch {
    issues.push("Not valid JSON: refuse and ask the model to try again.");
  }
  if (call) {
    const sch = (TOOL_SCHEMAS as any)[call.name];
    if (!sch) issues.push(`Unknown tool "${call.name}": not in the allow-list.`);
    else {
      const a = call.arguments ?? {};
      for (const r of sch.required) if (!(r in a)) issues.push(`Missing required argument "${r}".`);
      for (const [k, v] of Object.entries(a)) {
        const spec = sch.args[k];
        if (!spec) {
          issues.push(`Unexpected argument "${k}": reject, do not pass it through.`);
          continue;
        }
        if (spec.type === "integer" && !Number.isInteger(v)) issues.push(`"${k}" must be an integer, got ${JSON.stringify(v)}.`);
        else if (spec.type === "integer" && ((v as number) < spec.min || (v as number) > spec.max)) issues.push(`"${k}" = ${v} is outside the allowed range ${spec.min}–${spec.max}.`);
        if (spec.type === "string" && typeof v !== "string") issues.push(`"${k}" must be a string.`);
        else if (spec.enum && !spec.enum.includes(v)) issues.push(`"${k}" must be one of ${spec.enum.join(", ")}.`);
        else if (spec.maxLength && typeof v === "string" && v.length > spec.maxLength) issues.push(`"${k}" longer than ${spec.maxLength} characters.`);
      }
    }
  }
  return (
    <LabFrame title="Validate a model's tool call before running it" tag="Safety tool">
      <div className="row">
        {Object.keys(SAMPLES).map((k) => (
          <button key={k} onClick={() => setTxt(SAMPLES[k])}>
            {k}
          </button>
        ))}
      </div>
      <div className="labgrid">
        <div>
          <textarea rows={5} value={txt} onChange={(e) => setTxt(e.target.value)} aria-label="Tool call JSON" />
          <p className={issues.length ? "warnline" : "okline"}>{issues.length ? "REFUSE: do not execute" : "ALLOW: matches the schema, execute (with the device's own safety limits too)"}</p>
          {issues.length > 0 && (
            <ul className="warnlist">
              {issues.map((i) => (
                <li key={i}>{i}</li>
              ))}
            </ul>
          )}
        </div>
        <div>
          <small className="muted">Allowed tools (the schema you registered)</small>
          <pre className="out small">{JSON.stringify(TOOL_SCHEMAS, null, 1)}</pre>
        </div>
      </div>
      <p className="muted small">The model only proposes a call. Your code checks it against an allow-list and schema (types, ranges, enums, no extra keys) before anything runs. Edit the JSON and watch the verdict change.</p>
    </LabFrame>
  );
}

/* ================= Input pin: pull-ups, floating pins, button wiring ================= */
export function PinLab() {
  const [pull, setPull] = useState<"none (floating)" | "pull-up" | "pull-down">("none (floating)");
  const [btn, setBtn] = useState<"to GND" | "to 3.3 V">("to GND");
  const [emi, setEmi] = useState(0.35);
  const [bounce, setBounce] = useState(true);
  const [seed, setSeed] = useState(1);
  const data = useMemo(() => {
    const r = rng(seed);
    const pressed = (t: number) => t >= 25 && t < 45;
    const reads = range(70).map((t) => {
      const pr = pressed(t);
      const bouncing = bounce && ((t >= 25 && t < 27) || (t >= 45 && t < 47));
      const btnClosed = pr || (bouncing && r() < 0.5);
      let level: number;
      if (btnClosed) level = btn === "to GND" ? 0 : 1;
      else if (pull === "pull-up") level = 1;
      else if (pull === "pull-down") level = 0;
      else level = r() < emi ? 1 : 0; // floating: picks up noise
      return { t, pressed: pr, level };
    });
    const expect = reads.map((x) => (btn === "to GND" ? (x.pressed ? 0 : 1) : x.pressed ? 1 : 0));
    const wrong = reads.filter((x, i) => x.level !== expect[i]).length;
    return { reads, wrong };
  }, [pull, btn, emi, bounce, seed]);
  const correct = btn === "to GND" ? pull === "pull-up" : pull === "pull-down";
  const verdict = pull === "none (floating)" ? "Floating input: the value is random whenever the button is open." : correct ? "Correct wiring: a defined level when released, the opposite when pressed." : "Wrong pull for this button: the pin never changes when you press it.";
  return (
    <LabFrame title="A GPIO input: pull-up, pull-down or floating?">
      <LineChart
        series={[
          { name: "pin reads", pts: data.reads.flatMap((x) => [[x.t, x.level], [x.t + 1, x.level]] as [number, number][]), color: "var(--c-model)" },
          { name: "button pressed", pts: data.reads.flatMap((x) => [[x.t, x.pressed ? 0.5 : 0], [x.t + 1, x.pressed ? 0.5 : 0]] as [number, number][]), color: "var(--c-data)", dashed: true },
        ]}
        yDomain={[-0.1, 1.2]}
        xLabel="time (samples)"
        yLabel="level"
        height={190}
      />
      <div className="labgrid">
        <div className="controls">
          <Seg value={pull} options={["none (floating)", "pull-up", "pull-down"] as const} onChange={setPull} />
          <div className="row">
            <span className="muted">Button connects the pin</span>
            <Seg value={btn} options={["to GND", "to 3.3 V"] as const} onChange={setBtn} />
          </div>
          {pull === "none (floating)" && <Slider label="Electrical noise (how often a floating pin reads 1)" value={emi} min={0} max={1} step={0.05} onChange={setEmi} />}
          <Toggle label="Contact bounce" value={bounce} onChange={setBounce} />
          <button onClick={() => setSeed(seed + 1)}>Resample noise</button>
        </div>
        <div>
          <div className="stats">
            <Stat label="Wrong readings" value={`${data.wrong} / 70`} tone={data.wrong ? "bad" : "ok"} />
          </div>
          <p className={correct ? "okline" : "warnline"}>{verdict}</p>
          <p className="muted small">Pressed is samples 25–44. A pull resistor gives the pin a defined level when nothing drives it. The usual wiring is button-to-GND with a pull-up, so pressed reads 0. Try every combination, then turn bounce on and off to see why debouncing is needed.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Threat model: toggle controls, see what remains exposed ================= */
const CONTROLS = [
  { id: "uniq", label: "Unique credentials per device" },
  { id: "tls", label: "TLS on the broker (verified)" },
  { id: "acl", label: "Per-device topic ACLs" },
  { id: "sign", label: "Signed firmware updates" },
  { id: "boot", label: "Secure boot + flash encryption" },
  { id: "mfa", label: "MFA on the dashboard" },
  { id: "rate", label: "Rate limits and device-side safety limits" },
  { id: "log", label: "Audit logging" },
  { id: "nodef", label: "No default passwords, debug ports locked" },
];
const THREATS: { cat: string; what: string; stops: string[]; weight: number }[] = [
  { cat: "Spoofing", what: "Attacker pretends to be a sensor and sends fake readings", stops: ["uniq", "tls"], weight: 2 },
  { cat: "Spoofing", what: "Attacker logs into the dashboard with a stolen password", stops: ["mfa"], weight: 2 },
  { cat: "Tampering", what: "Commands to the pump are altered or forged on the network", stops: ["tls", "acl"], weight: 3 },
  { cat: "Tampering", what: "Malicious firmware is installed over the air", stops: ["sign", "boot"], weight: 3 },
  { cat: "Repudiation", what: "Nobody can tell who switched the pump on", stops: ["log", "uniq"], weight: 1 },
  { cat: "Information disclosure", what: "Anyone on the network can read all telemetry", stops: ["tls", "acl"], weight: 2 },
  { cat: "Information disclosure", what: "Secrets are read from a stolen device's flash", stops: ["boot", "uniq"], weight: 2 },
  { cat: "Denial of service", what: "Flooding the broker or pump commands overloads the system", stops: ["rate"], weight: 2 },
  { cat: "Elevation of privilege", what: "A device credential allows admin topics or default login works", stops: ["acl", "nodef"], weight: 3 },
];
export function ThreatModelLab() {
  const [on, setOn] = useState<Record<string, boolean>>({});
  const status = THREATS.map((t) => {
    const n = t.stops.filter((s) => on[s]).length;
    return { ...t, state: n === t.stops.length ? "mitigated" : n > 0 ? "partial" : "exposed", n };
  });
  const risk = status.reduce((s, t) => s + t.weight * (t.state === "exposed" ? 1 : t.state === "partial" ? 0.4 : 0), 0);
  const max = THREATS.reduce((s, t) => s + t.weight, 0);
  const cats = [...new Set(THREATS.map((t) => t.cat))];
  return (
    <LabFrame title="Threat model: which controls close which risks?" tag="Security tool">
      <div className="labgrid">
        <div className="controls">
          {CONTROLS.map((c) => (
            <Toggle key={c.id} label={c.label} value={!!on[c.id]} onChange={(v) => setOn({ ...on, [c.id]: v })} />
          ))}
          <div className="row">
            <button onClick={() => setOn(Object.fromEntries(CONTROLS.map((c) => [c.id, true])))}>Enable all</button>
            <button onClick={() => setOn({})}>Clear</button>
          </div>
        </div>
        <div>
          <div className="stats">
            <Stat label="Residual risk" value={`${Math.round((risk / max) * 100)}%`} tone={risk / max > 0.5 ? "bad" : risk / max > 0.15 ? "warn" : "ok"} />
            <Stat label="Threats fully mitigated" value={`${status.filter((s) => s.state === "mitigated").length} / ${THREATS.length}`} />
          </div>
          {cats.map((c) => (
            <div key={c}>
              <h5>{c}</h5>
              {status.filter((s) => s.cat === c).map((s, i) => (
                <div key={i} className={"threat " + s.state}>
                  <b>{s.state === "mitigated" ? "✅" : s.state === "partial" ? "🟡" : "🔴"}</b> {s.what}
                  <small className="muted"> · needs: {s.stops.map((x) => CONTROLS.find((k) => k.id === x)!.label).join(" + ")}</small>
                </div>
              ))}
            </div>
          ))}
          <p className="muted small">Each threat is closed only when all its listed controls are on (defence in depth). Try the cheapest set that drives residual risk below 15%: per-device credentials, TLS and ACLs together remove most network threats.</p>
        </div>
      </div>
    </LabFrame>
  );
}
