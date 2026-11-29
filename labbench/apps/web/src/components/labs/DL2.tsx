import { useEffect, useMemo, useRef, useState } from "react";
import { makeData, type DatasetName } from "../../lib/datasets";
import { rng, gauss, fmt, linspace, range, softmax, sigmoid, mean, clamp } from "../../lib/rng";
import { PlotCanvas } from "../ui/PlotCanvas";
import { LineChart, Bars, Heatmap } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, useLoop } from "../ui/Controls";

/* ================= Word embeddings ================= */
// Hand-made toy vectors (dims: royalty, gender(+male), age(+adult), animal, food). Real embeddings are learned and have hundreds of dims.
const DIMS = ["royalty", "male↔female", "child↔adult", "animal", "food"];
const VEC: Record<string, number[]> = {
  king: [0.95, 0.9, 0.85, 0, 0],
  queen: [0.95, -0.9, 0.85, 0, 0],
  prince: [0.85, 0.9, 0.2, 0, 0],
  princess: [0.85, -0.9, 0.2, 0, 0],
  man: [0.05, 0.9, 0.85, 0, 0],
  woman: [0.05, -0.9, 0.85, 0, 0],
  boy: [0.02, 0.9, 0.15, 0, 0],
  girl: [0.02, -0.9, 0.15, 0, 0],
  dog: [0, 0.1, 0.8, 0.95, 0],
  puppy: [0, 0.1, 0.1, 0.95, 0],
  cat: [0, -0.1, 0.8, 0.9, 0],
  kitten: [0, -0.1, 0.1, 0.9, 0],
  apple: [0, 0, 0.5, 0, 0.95],
  bread: [0, 0, 0.5, 0, 0.9],
  cake: [0.15, 0, 0.5, 0, 0.85],
};
const cos = (a: number[], b: number[]) => {
  const d = a.reduce((s, v, i) => s + v * b[i], 0);
  return d / (Math.hypot(...a) * Math.hypot(...b) || 1);
};
export function EmbeddingExplorer() {
  const words = Object.keys(VEC);
  const [ax, setAx] = useState(1);
  const [ay, setAy] = useState(2);
  const [sel, setSel] = useState("king");
  const [a, setA] = useState("king");
  const [b, setB] = useState("man");
  const [c, setC] = useState("woman");
  const res = VEC[a].map((v, i) => v - VEC[b][i] + VEC[c][i]);
  const ranked = words.filter((w) => ![a, b, c].includes(w)).map((w) => ({ w, s: cos(res, VEC[w]) })).sort((x, y) => y.s - x.s);
  const pts = words.map((w) => [VEC[w][ax], VEC[w][ay]] as [number, number]);
  return (
    <LabFrame title="Word embeddings: meaning as direction">
      <div className="labgrid">
        <div>
          <svg viewBox="-1.3 -1.3 2.6 2.6" className="embsvg" aria-label="Embedding scatter">
            <line x1={-1.2} x2={1.2} y1={0} y2={0} className="axis" strokeWidth={0.01} />
            <line y1={-1.2} y2={1.2} x1={0} x2={0} className="axis" strokeWidth={0.01} />
            {words.map((w, i) => (
              <g key={w} onClick={() => setSel(w)} style={{ cursor: "pointer" }}>
                <circle cx={pts[i][0]} cy={-pts[i][1]} r={w === sel ? 0.05 : 0.03} fill={w === sel ? "var(--c-model)" : "var(--c-data)"} />
                <text x={pts[i][0] + 0.05} y={-pts[i][1] + 0.02} fontSize={0.09} fill="var(--fg)">
                  {w}
                </text>
              </g>
            ))}
            <circle cx={res[ax]} cy={-res[ay]} r={0.05} fill="none" stroke="var(--c-loss)" strokeWidth={0.02} />
          </svg>
          <div className="row">
            <Select label="x axis" value={String(ax)} options={DIMS.map((d, i) => ({ value: String(i), label: d }))} onChange={(v) => setAx(+v)} />
            <Select label="y axis" value={String(ay)} options={DIMS.map((d, i) => ({ value: String(i), label: d }))} onChange={(v) => setAy(+v)} />
          </div>
        </div>
        <div className="controls">
          <h5>Analogy arithmetic</h5>
          <div className="row">
            <Select label="" value={a} options={words} onChange={setA} /> −
            <Select label="" value={b} options={words} onChange={setB} /> +
            <Select label="" value={c} options={words} onChange={setC} />
          </div>
          <p>
            Nearest word: <b>{ranked[0].w}</b> (cosine {ranked[0].s.toFixed(3)}). Purple ring = the computed vector.
          </p>
          <h5>Most similar to "{sel}" (click a point)</h5>
          <Bars items={words.filter((w) => w !== sel).map((w) => ({ label: w, value: cos(VEC[sel], VEC[w]) })).sort((x, y) => y.value - x.value).slice(0, 6)} max={1} digits={3} />
          <p className="muted small">These 5-number vectors are hand-made so you can read each dimension. Learned embeddings (word2vec, transformer token embeddings) discover such directions on their own, spread over hundreds of dimensions.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Attention ================= */
const SENT = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "tired"];
function headPattern(kind: string) {
  const n = SENT.length;
  return range(n).map((i) =>
    softmax(
      range(n).map((j) => {
        if (j > i) return -1e9; // causal mask
        if (kind === "previous token") return j === i - 1 ? 4 : j === i ? 1 : 0;
        if (kind === "coreference") {
          if (SENT[i] === "it") return j === 1 ? 5 : j === 5 ? 2.2 : 0;
          if (SENT[i] === "tired") return j === 1 ? 3 : j === 7 ? 3 : 0;
          return j === i ? 2 : 0;
        }
        if (kind === "first token (sink)") return j === 0 ? 3 : 0;
        return 0;
      }),
    ),
  );
}
export function AttentionExplorer() {
  const [tab, setTab] = useState<"mechanics" | "sentence heads">("mechanics");
  const [keys, setKeys] = useState<[number, number][]>([
    [1, 0.2],
    [0.2, 1],
    [-0.8, 0.5],
    [0.6, -0.9],
  ]);
  const toks = ["cat", "sat", "on", "mat"];
  const vals: [number, number][] = [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
  ];
  const [q, setQ] = useState<[number, number]>([0.9, 0.4]);
  const [temp, setTemp] = useState(1);
  const [drag, setDrag] = useState<number | "q" | null>(null);
  const [head, setHead] = useState("coreference");
  const [row, setRow] = useState(7);
  const d = 2;
  const scores = keys.map((k) => (k[0] * q[0] + k[1] * q[1]) / Math.sqrt(d));
  const wts = softmax(scores, temp);
  const out: [number, number] = [wts.reduce((s, w, i) => s + w * vals[i][0], 0), wts.reduce((s, w, i) => s + w * vals[i][1], 0)];
  const svgPt = (e: React.MouseEvent<SVGSVGElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 3 - 1.5, -(((e.clientY - r.top) / r.height) * 3 - 1.5)];
  };
  const H = headPattern(head);
  return (
    <LabFrame title="Attention: who looks at whom">
      <Seg value={tab} options={["mechanics", "sentence heads"] as const} onChange={setTab} />
      {tab === "mechanics" ? (
        <div className="labgrid">
          <div>
            <svg
              viewBox="-1.5 -1.5 3 3"
              className="embsvg"
              onMouseMove={(e) => {
                if (drag === null) return;
                const p = svgPt(e);
                if (drag === "q") setQ(p);
                else setKeys(keys.map((k, i) => (i === drag ? p : k)));
              }}
              onMouseUp={() => setDrag(null)}
              onMouseLeave={() => setDrag(null)}
              aria-label="Drag the query and key vectors"
            >
              <line x1={-1.4} x2={1.4} y1={0} y2={0} className="axis" strokeWidth={0.01} />
              <line y1={-1.4} y2={1.4} x1={0} x2={0} className="axis" strokeWidth={0.01} />
              {keys.map((k, i) => (
                <g key={i}>
                  <line x1={0} y1={0} x2={k[0]} y2={-k[1]} stroke="var(--c-data)" strokeWidth={0.02 + wts[i] * 0.08} />
                  <circle cx={k[0]} cy={-k[1]} r={0.08} fill="var(--c-data)" onMouseDown={() => setDrag(i)} style={{ cursor: "grab" }} />
                  <text x={k[0] + 0.1} y={-k[1]} fontSize={0.13} fill="var(--fg)">
                    key "{toks[i]}"
                  </text>
                </g>
              ))}
              <line x1={0} y1={0} x2={q[0]} y2={-q[1]} stroke="var(--c-model)" strokeWidth={0.04} />
              <circle cx={q[0]} cy={-q[1]} r={0.1} fill="var(--c-model)" onMouseDown={() => setDrag("q")} style={{ cursor: "grab" }} />
              <text x={q[0] + 0.1} y={-q[1] - 0.08} fontSize={0.13} fill="var(--c-model)">
                query
              </text>
              <circle cx={out[0]} cy={-out[1]} r={0.07} fill="var(--c-loss)" />
              <text x={out[0] + 0.1} y={-out[1] + 0.12} fontSize={0.11} fill="var(--c-loss)">
                output
              </text>
            </svg>
            <p className="muted small">Drag the query (orange) or any key (teal). Thicker key line = more attention.</p>
          </div>
          <div className="controls">
            <table className="mini">
              <thead>
                <tr>
                  <th>token</th>
                  <th>q·k/√d</th>
                  <th>weight</th>
                </tr>
              </thead>
              <tbody>
                {toks.map((t, i) => (
                  <tr key={t}>
                    <td>{t}</td>
                    <td>{fmt(scores[i], 3)}</td>
                    <td>
                      <span className="inlinebar" style={{ width: `${wts[i] * 100}%` }} /> {(wts[i] * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Slider label="Softmax temperature" value={temp} min={0.1} max={5} step={0.05} onChange={setTemp} />
            <p className="small">
              Attention(q, K, V) = softmax(q·Kᵀ / √d) · V. Each key is a label saying "what I contain"; the query says "what I am looking for". Dot product = match score. Softmax turns scores into weights that sum to 1. The output is the weighted mix of values (here each value is a unit arrow).
            </p>
            <p className="small">
              Output = ({fmt(out[0], 2)}, {fmt(out[1], 2)})
            </p>
          </div>
        </div>
      ) : (
        <>
          <div className="row">
            <Select label="Head type" value={head} options={["coreference", "previous token", "first token (sink)"]} onChange={setHead} />
            <span className="muted small">Patterns are hand-authored to illustrate kinds of heads researchers find in trained models.</span>
          </div>
          <Heatmap data={H} rowLabels={SENT} colLabels={SENT} digits={2} showValues={false} onCell={(r) => setRow(r)} />
          <p className="small">
            Row = the token doing the looking (query). Column = the token looked at (key). Upper triangle is empty because a causal model cannot look at the future. Click a row.
          </p>
          <Bars items={SENT.slice(0, row + 1).map((t, j) => ({ label: t, value: H[row][j] }))} max={1} />
          <p className="muted small">"{SENT[row]}" attends mostly to "{SENT[H[row].indexOf(Math.max(...H[row]))]}".</p>
        </>
      )}
    </LabFrame>
  );
}

/* ================= Positional encoding ================= */
export function PosEncodingViz() {
  const [dm, setDm] = useState(32);
  const [p, setP] = useState(10);
  const L = 50;
  const pe = (pos: number) => range(dm).map((i) => (i % 2 === 0 ? Math.sin(pos / 10000 ** (i / dm)) : Math.cos(pos / 10000 ** ((i - 1) / dm))));
  const M = range(L).map(pe);
  const sims = range(L).map((q) => [q, M[p].reduce((s, v, i) => s + v * M[q][i], 0) / dm] as [number, number]);
  return (
    <LabFrame title="Positional encoding: giving tokens a sense of order">
      <Heatmap data={M.slice(0, 30)} rowLabels={range(30).map((i) => "pos " + i)} diverging showValues={false} />
      <div className="labgrid">
        <div className="controls">
          <Slider label="Model width d" value={dm} min={8} max={64} step={8} onChange={setDm} />
          <Slider label="Compare position" value={p} min={0} max={L - 1} step={1} onChange={setP} />
          <p className="small">Each row is the vector added to the token at that position. Left columns wiggle fast (fine position), right columns slowly (coarse position), like the hands of a clock.</p>
        </div>
        <LineChart series={[{ name: "similarity", pts: sims }]} xLabel="position" yLabel={`similarity to pos ${p}`} vLines={[{ x: p }]} height={180} />
      </div>
    </LabFrame>
  );
}

/* ================= BPE tokenizer ================= */
export function TokenizerLab() {
  const [text, setText] = useState("low lower lowest newer newest wider widest low low lower");
  const [merges, setMerges] = useState(8);
  const result = useMemo(() => {
    const words = text.toLowerCase().split(/\s+/).filter(Boolean);
    let corpus = words.map((w) => [...w, "_"]);
    const learned: string[] = [];
    for (let m = 0; m < merges; m++) {
      const counts = new Map<string, number>();
      for (const w of corpus) for (let i = 0; i < w.length - 1; i++) counts.set(w[i] + "\u0001" + w[i + 1], (counts.get(w[i] + "\u0001" + w[i + 1]) ?? 0) + 1);
      let best = "",
        bc = 1;
      for (const [k, c] of counts) if (c > bc) [best, bc] = [k, c];
      if (!best) break;
      const [a, b] = best.split("\u0001");
      learned.push(`${a} + ${b} → ${a + b} (seen ${bc}×)`);
      corpus = corpus.map((w) => {
        const o: string[] = [];
        for (let i = 0; i < w.length; i++) {
          if (i < w.length - 1 && w[i] === a && w[i + 1] === b) {
            o.push(a + b);
            i++;
          } else o.push(w[i]);
        }
        return o;
      });
    }
    return { corpus, learned, words };
  }, [text, merges]);
  const COLS = ["#2a9d8f33", "#e76f5133", "#2f6fed33", "#c9a22733", "#9b5de533"];
  const total = result.corpus.reduce((s, w) => s + w.length, 0);
  return (
    <LabFrame title="Tokenization with byte-pair encoding (BPE)">
      <textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} aria-label="Text to tokenize" />
      <Slider label="Merges learned" value={merges} min={0} max={30} step={1} onChange={setMerges} />
      <div className="tokens">
        {result.corpus.map((w, i) => (
          <span key={i} className="tokword">
            {w.map((t, j) => (
              <span key={j} className="tok" style={{ background: COLS[(i + j) % COLS.length] }}>
                {t.replace(/_$/, "·")}
              </span>
            ))}
          </span>
        ))}
      </div>
      <div className="stats">
        <Stat label="Characters" value={result.words.join("").length + result.words.length} />
        <Stat label="BPE tokens" value={total} />
        <Stat label="Words" value={result.words.length} />
      </div>
      <details>
        <summary>Merge rules learned (in order)</summary>
        <ol className="small">
          {result.learned.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ol>
      </details>
      <p className="muted small">BPE starts from characters and repeatedly glues together the most frequent neighbouring pair. Common words become one token, rare words split into reusable pieces (· marks a word end). Models see tokens, not letters, which is why they struggle to count letters.</p>
    </LabFrame>
  );
}

/* ================= Sampling ================= */
export function SamplingLab({ prompt = "The weather today is", tokens, logits }: { prompt?: string; tokens?: string[]; logits?: number[] }) {
  const toks = tokens ?? ["sunny", "cloudy", "rainy", "nice", "cold", "beautiful", "purple", "a", "banana", "unknown"];
  const lg = logits ?? [3.2, 2.8, 2.5, 2.2, 1.9, 1.5, -0.5, 0.8, -2, 0.1];
  const [T, setT] = useState(1);
  const [k, setK] = useState(toks.length);
  const [p, setP] = useState(1);
  const [samples, setSamples] = useState<string[]>([]);
  const seed = useRef(1);
  const probs = softmax(lg, T);
  const order = probs.map((pr, i) => ({ pr, i })).sort((a, b) => b.pr - a.pr);
  const keep = new Set<number>();
  let cum = 0;
  for (const [rank, o] of order.entries()) {
    if (rank >= k) break;
    if (cum >= p && keep.size > 0) break;
    keep.add(o.i);
    cum += o.pr;
  }
  const z = [...keep].reduce((s, i) => s + probs[i], 0);
  const final = probs.map((pr, i) => (keep.has(i) ? pr / z : 0));
  const draw = (n: number) => {
    const r = rng(seed.current++);
    const out: string[] = [];
    for (let s = 0; s < n; s++) {
      let u = r(),
        i = 0;
      while (u > final[i] && i < final.length - 1) u -= final[i++];
      out.push(toks[i]);
    }
    setSamples(out);
  };
  const ent = -final.reduce((s, q) => s + (q > 0 ? q * Math.log2(q) : 0), 0);
  return (
    <LabFrame title="How a language model picks the next token">
      <p>
        Prompt: <b>{prompt} …</b>
      </p>
      <div className="labgrid">
        <div>
          <Bars items={toks.map((t, i) => ({ label: t, value: final[i], color: keep.has(i) ? "var(--accent)" : "var(--line)" }))} max={1} digits={3} />
          <p className="muted small">Bars: final probabilities after temperature, top-k and top-p. Grey = removed.</p>
        </div>
        <div className="controls">
          <Slider label="Temperature" value={T} min={0.05} max={3} step={0.05} onChange={setT} />
          <Slider label="Top-k" value={k} min={1} max={toks.length} step={1} onChange={setK} />
          <Slider label="Top-p (nucleus)" value={p} min={0.05} max={1} step={0.05} onChange={setP} />
          <div className="row">
            <button className="primary" onClick={() => draw(1)}>
              Sample 1
            </button>
            <button onClick={() => draw(20)}>Sample 20</button>
          </div>
          {samples.length > 0 && <p className="samples">{samples.join(", ")}</p>}
          <Stat label="Entropy (randomness)" value={ent.toFixed(2) + " bits"} />
          <p className="muted small">Low temperature → near-greedy, repetitive. High temperature → creative but can pick nonsense like "purple". Top-k/top-p cut off the unlikely tail.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Latent space ================= */
function Face({ z1, z2, glitch = 0, size = 60 }: { z1: number; z2: number; glitch?: number; size?: number }) {
  const r = rng(Math.floor((z1 + 3) * 100 + (z2 + 3) * 10000));
  const j = () => (r() - 0.5) * glitch * 30;
  const smile = z1 * 14;
  const eye = 3 + (z2 + 1) * 3;
  return (
    <svg viewBox="0 0 60 60" width={size} height={size} className="face">
      <circle cx={30 + j()} cy={30 + j()} r={26} fill="var(--card)" stroke="var(--fg)" strokeWidth={2} />
      <circle cx={21 + j()} cy={24 + j()} r={eye} fill="var(--fg)" />
      <circle cx={39 + j()} cy={24 + j()} r={eye} fill="var(--fg)" />
      <path d={`M ${17 + j()} ${40} Q 30 ${40 + smile + j()} ${43 + j()} 40`} stroke="var(--fg)" strokeWidth={2.5} fill="none" />
    </svg>
  );
}
export function LatentSpaceViz() {
  const [z, setZ] = useState<[number, number]>([0.5, 0]);
  const [mode, setMode] = useState<"autoencoder" | "VAE">("VAE");
  const train: [number, number][] = [
    [-0.8, -0.7],
    [0.7, -0.6],
    [-0.6, 0.7],
    [0.8, 0.8],
    [0, 0.1],
  ];
  const gap = Math.min(...train.map((t) => Math.hypot(t[0] - z[0], t[1] - z[1])));
  const glitch = mode === "autoencoder" ? clamp((gap - 0.25) * 2.5, 0, 1) : 0;
  return (
    <LabFrame title="Latent space: a map of possible outputs">
      <div className="labgrid">
        <div>
          <svg
            viewBox="-1.1 -1.1 2.2 2.2"
            className="embsvg"
            onClick={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              setZ([((e.clientX - r.left) / r.width) * 2.2 - 1.1, -(((e.clientY - r.top) / r.height) * 2.2 - 1.1)]);
            }}
            onMouseMove={(e) => {
              if (e.buttons !== 1) return;
              const r = e.currentTarget.getBoundingClientRect();
              setZ([((e.clientX - r.left) / r.width) * 2.2 - 1.1, -(((e.clientY - r.top) / r.height) * 2.2 - 1.1)]);
            }}
            aria-label="Latent space pad; click or drag"
          >
            {mode === "VAE" && <circle cx={0} cy={0} r={1} fill="rgba(47,111,237,.08)" />}
            {train.map((t, i) => (
              <circle key={i} cx={t[0]} cy={-t[1]} r={mode === "VAE" ? 0.25 : 0.04} fill="rgba(42,157,143,.35)" />
            ))}
            <circle cx={z[0]} cy={-z[1]} r={0.05} fill="var(--c-model)" />
            <text x={-1.05} y={1.05} fontSize={0.08} fill="var(--muted)">
              z1: frown → smile
            </text>
            <text x={-1.05} y={-0.98} fontSize={0.08} fill="var(--muted)">
              z2: small → big eyes
            </text>
          </svg>
        </div>
        <div className="controls">
          <Seg value={mode} options={["autoencoder", "VAE"] as const} onChange={setMode} />
          <div className="facebig">
            <Face z1={z[0]} z2={z[1]} glitch={glitch} size={140} />
          </div>
          <p className="small">
            z = ({z[0].toFixed(2)}, {z[1].toFixed(2)}) {glitch > 0.3 && "→ garbage: no training example was encoded near here."}
          </p>
          <p className="muted small">The decoder turns 2 numbers into a face. A plain autoencoder only learns tight spots around training examples (teal dots), so gaps decode badly. A VAE forces codes to be fuzzy clouds that overlap and fill a smooth region, so any point you pick decodes to something sensible. That is what makes it generative.</p>
        </div>
      </div>
      <div className="facegrid">
        {linspace(-1, 1, 7).map((b) =>
          linspace(-1, 1, 7).map((a) => {
            const g = mode === "autoencoder" ? clamp((Math.min(...train.map((t) => Math.hypot(t[0] - a, t[1] - b))) - 0.25) * 2.5, 0, 1) : 0;
            return <Face key={a + "," + b} z1={a} z2={b} glitch={g} size={44} />;
          }),
        )}
      </div>
    </LabFrame>
  );
}

/* ================= GAN in 1D ================= */
export function GANViz() {
  const [realMu, setRealMu] = useState(2.5);
  const [lrD, setLrD] = useState(0.05);
  const [lrG, setLrG] = useState(0.05);
  const [running, setRunning] = useState(false);
  const st = useRef({ a: 0.5, b: -1, w1: 0, w2: 0, c: 0, t: 0, seed: 1 });
  const [hist, setHist] = useState<{ t: number; d: number; g: number; mu: number; sd: number }[]>([]);
  const [, force] = useState(0);
  const reset = () => {
    st.current = { a: 0.5, b: -1, w1: 0, w2: 0, c: 0, t: 0, seed: 1 };
    setHist([]);
    force((v) => v + 1);
  };
  useLoop(
    running,
    () => {
      const s = st.current;
      const r = rng(s.seed++);
      const B = 64;
      let lD = 0,
        lG = 0;
      for (let it = 0; it < 5; it++) {
        const real = range(B).map(() => realMu + gauss(r) * 0.5);
        const z = range(B).map(() => gauss(r));
        const fake = z.map((zz) => s.a * zz + s.b);
        const sc = (x: number) => s.w1 * x + s.w2 * x * x * 0.1 + s.c;
        let g1 = 0,
          g2 = 0,
          gc = 0;
        for (const x of real) {
          const d = sigmoid(sc(x));
          lD -= Math.log(d + 1e-9) / B;
          g1 -= ((1 - d) * x) / B;
          g2 -= ((1 - d) * x * x * 0.1) / B;
          gc -= (1 - d) / B;
        }
        for (const x of fake) {
          const d = sigmoid(sc(x));
          lD -= Math.log(1 - d + 1e-9) / B;
          g1 += (d * x) / B;
          g2 += (d * x * x * 0.1) / B;
          gc += d / B;
        }
        s.w1 -= lrD * g1;
        s.w2 -= lrD * g2;
        s.c -= lrD * gc;
        let ga = 0,
          gb = 0;
        z.forEach((zz) => {
          const x = s.a * zz + s.b;
          const d = sigmoid(sc(x));
          lG -= Math.log(d + 1e-9) / B;
          const dx = -(1 - d) * (s.w1 + 0.2 * s.w2 * x);
          ga += (dx * zz) / B;
          gb += dx / B;
        });
        s.a -= lrG * ga;
        s.b -= lrG * gb;
        s.t++;
      }
      setHist((h) => [...h, { t: s.t, d: lD / 5, g: lG / 5, mu: s.b, sd: Math.abs(s.a) }].slice(-400));
    },
    20,
  );
  const s = st.current;
  const xs = linspace(-3, 6, 120);
  const dens = (m: number, sd: number) => xs.map((x) => [x, Math.exp(-((x - m) ** 2) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI))] as [number, number]);
  return (
    <LabFrame title="A GAN in one dimension">
      <LineChart
        series={[
          { name: "real data", pts: dens(realMu, 0.5), color: "var(--c-data)" },
          { name: "generator's fakes", pts: dens(s.b, Math.max(0.05, Math.abs(s.a))), color: "var(--c-model)" },
          { name: "discriminator: P(real)", pts: xs.map((x) => [x, sigmoid(s.w1 * x + s.w2 * x * x * 0.1 + s.c)]), color: "var(--c-loss)", dashed: true },
        ]}
        xLabel="x"
        yLabel="density / probability"
        yDomain={[0, 1.2]}
        height={230}
      />
      <div className="labgrid">
        <div className="controls">
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>
              {running ? "⏸ Pause" : "▶ Train"}
            </button>
            <button onClick={reset}>Reset</button>
            <span className="muted">step {s.t}</span>
          </div>
          <Slider label="Real data centre" value={realMu} min={-1} max={5} step={0.1} onChange={setRealMu} />
          <Slider label="Discriminator learning rate" value={lrD} min={0.001} max={0.5} log onChange={setLrD} />
          <Slider label="Generator learning rate" value={lrG} min={0.001} max={0.5} log onChange={setLrG} />
          <p className="small">
            Generator: x = {fmt(s.a, 2)}·z + {fmt(s.b, 2)} (z is random noise). It never sees real data; it only learns from the discriminator's judgement.
          </p>
        </div>
        {hist.length > 1 && (
          <LineChart
            series={[
              { name: "D loss", pts: hist.map((h) => [h.t, h.d]) },
              { name: "G loss", pts: hist.map((h) => [h.t, h.g]) },
            ]}
            xLabel="step"
            yLabel="loss"
            height={170}
          />
        )}
      </div>
      <p className="muted small">Watch the two losses fight. Try a much larger discriminator learning rate: D wins too easily, its gradients saturate and G stalls. This instability is why GAN training is notoriously tricky.</p>
    </LabFrame>
  );
}

/* ================= Diffusion ================= */
export function DiffusionViz({ shape = "moons" }: { shape?: DatasetName }) {
  const T = 50;
  const [ds, setDs] = useState<DatasetName>(shape);
  const [t, setT] = useState(0);
  const [mode, setMode] = useState<"forward (add noise)" | "reverse (generate)">("forward (add noise)");
  const [rt, setRt] = useState(T);
  const [running, setRunning] = useState(false);
  const data = useMemo(() => makeData(ds, 250, 0.03, 5).map((p) => [p.x, p.y]), [ds]);
  const betas = range(T).map((i) => 1e-4 + ((0.2 - 1e-4) * i) / (T - 1));
  const abar = useMemo(() => {
    const a: number[] = [];
    let p = 1;
    for (const b of betas) a.push((p *= 1 - b));
    return a;
  }, []);
  const eps = useMemo(() => {
    const r = rng(3);
    return data.map(() => [gauss(r), gauss(r)]);
  }, [data]);
  const noisy = t === 0 ? data : data.map((x, i) => [Math.sqrt(abar[t - 1]) * x[0] + Math.sqrt(1 - abar[t - 1]) * eps[i][0], Math.sqrt(abar[t - 1]) * x[1] + Math.sqrt(1 - abar[t - 1]) * eps[i][1]]);
  // reverse process with the ideal denoiser for this dataset (smoothed empirical distribution)
  const gen = useRef<number[][]>([]);
  const r2 = useRef(rng(9));
  const initGen = () => {
    const r = rng(11);
    gen.current = range(250).map(() => [gauss(r), gauss(r)]);
    r2.current = rng(9);
    setRt(T);
  };
  useEffect(initGen, [ds]);
  const reverseStep = () => {
    if (rt <= 0) return setRunning(false);
    const i = rt - 1;
    const ab = abar[i],
      b = betas[i];
    gen.current = gen.current.map((x) => {
      // E[x0 | x_t] under the data distribution
      let wsum = 0,
        m0 = 0,
        m1 = 0;
      const logs = data.map((d) => -((x[0] - Math.sqrt(ab) * d[0]) ** 2 + (x[1] - Math.sqrt(ab) * d[1]) ** 2) / (2 * (1 - ab) + 0.02));
      const mx = Math.max(...logs);
      data.forEach((d, k) => {
        const w = Math.exp(logs[k] - mx);
        wsum += w;
        m0 += w * d[0];
        m1 += w * d[1];
      });
      const x0 = [m0 / wsum, m1 / wsum];
      const epsHat = [(x[0] - Math.sqrt(ab) * x0[0]) / Math.sqrt(1 - ab), (x[1] - Math.sqrt(ab) * x0[1]) / Math.sqrt(1 - ab)];
      const meanX = [(x[0] - (b / Math.sqrt(1 - ab)) * epsHat[0]) / Math.sqrt(1 - b), (x[1] - (b / Math.sqrt(1 - ab)) * epsHat[1]) / Math.sqrt(1 - b)];
      const sd = i > 0 ? Math.sqrt(b) : 0;
      return [meanX[0] + sd * gauss(r2.current), meanX[1] + sd * gauss(r2.current)];
    });
    setRt(rt - 1);
  };
  useLoop(running && mode !== "forward (add noise)", reverseStep, 12);
  const pts = (mode === "forward (add noise)" ? noisy : gen.current).map((p) => ({ x: p[0] * 0.5, y: p[1] * 0.5, c: 1 }));
  return (
    <LabFrame title="Diffusion: destroy data with noise, then learn to undo it">
      <Seg value={mode} options={["forward (add noise)", "reverse (generate)"] as const} onChange={(m) => { setMode(m); setRunning(false); }} />
      <div className="labgrid">
        <PlotCanvas points={pts} size={300} />
        <div className="controls">
          <Select label="Training data shape" value={ds} options={["moons", "circles", "spiral", "blobs"] as DatasetName[]} onChange={setDs} />
          {mode === "forward (add noise)" ? (
            <>
              <Slider label="Noise step t" value={t} min={0} max={T} step={1} onChange={setT} />
              <p className="small">x_t = √ᾱ_t · x₀ + √(1−ᾱ_t) · ε. Signal kept: {(t ? Math.sqrt(abar[t - 1]) * 100 : 100).toFixed(1)}%. At t = {T} the data is indistinguishable from pure noise.</p>
            </>
          ) : (
            <>
              <div className="row">
                <button className="primary" onClick={() => setRunning(!running)} disabled={rt <= 0}>
                  {running ? "⏸ Pause" : "▶ Denoise"}
                </button>
                <button onClick={reverseStep}>One step</button>
                <button onClick={() => { setRunning(false); initGen(); }}>New noise</button>
              </div>
              <Stat label="Steps remaining" value={rt} />
              <p className="small">Start from pure noise. At each step a denoiser predicts the noise ε and removes a little of it. Here the denoiser is the mathematically ideal one for this dataset; a real model (a U-Net or transformer) learns to approximate it from examples.</p>
              <p className="muted small">The ideal denoiser lands exactly on training points: it memorizes. Real networks are imperfect, which is partly why they generalize to new samples. Memorization is a real privacy issue for image models.</p>
            </>
          )}
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Graph neural network: message passing ================= */
export function GNNViz() {
  const nodes = [
    [60, 60],
    [150, 40],
    [110, 140],
    [220, 110],
    [300, 50],
    [320, 160],
    [400, 100],
    [220, 210],
    [480, 60],
    [470, 170],
  ];
  const edges = [
    [0, 1],
    [0, 2],
    [1, 2],
    [1, 3],
    [2, 3],
    [3, 4],
    [3, 5],
    [4, 6],
    [5, 6],
    [2, 7],
    [6, 8],
    [6, 9],
    [8, 9],
    [5, 7],
  ];
  const [init, setInit] = useState<number[]>(() => nodes.map((_, i) => (i === 0 ? 1 : i === 8 ? -1 : 0)));
  const [layers, setLayers] = useState(0);
  const [selfW, setSelfW] = useState(0.5);
  const nb = nodes.map((_, i) => edges.filter((e) => e.includes(i)).map((e) => (e[0] === i ? e[1] : e[0])));
  const vals = useMemo(() => {
    let h = [...init];
    const all = [h];
    for (let l = 0; l < 12; l++) {
      h = h.map((v, i) => selfW * v + (1 - selfW) * mean(nb[i].map((j) => h[j])));
      all.push(h);
    }
    return all;
  }, [init, selfW]);
  const h = vals[layers];
  const spread = Math.max(...h) - Math.min(...h);
  return (
    <LabFrame title="Graph neural networks: message passing">
      <svg viewBox="0 0 540 250" className="gnnsvg" aria-label="Graph">
        {edges.map(([a, b], i) => (
          <line key={i} x1={nodes[a][0]} y1={nodes[a][1]} x2={nodes[b][0]} y2={nodes[b][1]} className="axis" />
        ))}
        {nodes.map(([x, y], i) => (
          <g key={i} onClick={() => setInit(init.map((v, j) => (j === i ? (v === 1 ? -1 : v === -1 ? 0 : 1) : v)))} style={{ cursor: "pointer" }}>
            <circle cx={x} cy={y} r={20} fill={h[i] >= 0 ? `rgba(231,111,81,${0.1 + Math.abs(h[i]) * 0.9})` : `rgba(47,111,237,${0.1 + Math.abs(h[i]) * 0.9})`} stroke="var(--fg)" />
            <text x={x} y={y + 4} textAnchor="middle" className="tick">
              {h[i].toFixed(2)}
            </text>
          </g>
        ))}
      </svg>
      <div className="labgrid">
        <div className="controls">
          <Slider label="Message-passing layers" value={layers} min={0} max={12} step={1} onChange={setLayers} />
          <Slider label="Weight on own value" value={selfW} min={0} max={1} step={0.05} onChange={setSelfW} />
          <Stat label="Spread between nodes" value={spread.toFixed(3)} tone={spread < 0.1 && layers > 3 ? "warn" : undefined} />
        </div>
        <p className="small">Click nodes to set their starting feature (orange +1, blue −1, white 0). Each layer, every node replaces its value with a mix of its own and its neighbours' average. After k layers a node "knows" about nodes up to k hops away. Too many layers and every node becomes the same value (over-smoothing).</p>
      </div>
    </LabFrame>
  );
}

/* ================= Q-learning grid world ================= */
const GRID = ["S...#.", ".#..#.", ".#....", "...#P.", ".#...G", "......"];
export function GridWorldLab() {
  const R = GRID.length,
    C = GRID[0].length;
  const [alpha, setAlpha] = useState(0.3);
  const [gamma, setGamma] = useState(0.95);
  const [eps, setEps] = useState(0.2);
  const [running, setRunning] = useState(false);
  const Q = useRef<number[][]>(range(R * C).map(() => [0, 0, 0, 0]));
  const [ep, setEp] = useState(0);
  const [rewards, setRewards] = useState<[number, number][]>([]);
  const r = useRef(rng(1));
  const moves = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1],
  ];
  const cell = (s: number) => GRID[Math.floor(s / C)][s % C];
  const start = 0;
  const stepEnv = (s: number, a: number): [number, number, boolean] => {
    const i = Math.floor(s / C) + moves[a][0],
      j = (s % C) + moves[a][1];
    if (i < 0 || j < 0 || i >= R || j >= C || GRID[i][j] === "#") return [s, -1, false];
    const ns = i * C + j;
    if (GRID[i][j] === "G") return [ns, 10, true];
    if (GRID[i][j] === "P") return [ns, -10, true];
    return [ns, -0.1, false];
  };
  const episode = () => {
    let s = start,
      total = 0;
    for (let t = 0; t < 100; t++) {
      const q = Q.current[s];
      const a = r.current() < eps ? Math.floor(r.current() * 4) : q.indexOf(Math.max(...q));
      const [ns, rew, done] = stepEnv(s, a);
      const target = rew + (done ? 0 : gamma * Math.max(...Q.current[ns]));
      q[a] += alpha * (target - q[a]);
      total += rew;
      s = ns;
      if (done) break;
    }
    return total;
  };
  useLoop(
    running,
    () => {
      const tot: number[] = [];
      for (let k = 0; k < 5; k++) tot.push(episode());
      setEp((e) => {
        const ne = e + 5;
        setRewards((rw) => [...rw, [ne, mean(tot)] as [number, number]].slice(-300));
        return ne;
      });
    },
    20,
  );
  const greedyPath = useMemo(() => {
    const path = [start];
    let s = start;
    for (let t = 0; t < 40; t++) {
      const q = Q.current[s];
      const [ns, , done] = stepEnv(s, q.indexOf(Math.max(...q)));
      if (path.includes(ns) && !done) break;
      path.push(ns);
      s = ns;
      if (done) break;
    }
    return new Set(path);
  }, [ep]);
  const maxQ = Math.max(1e-6, ...Q.current.map((q) => Math.abs(Math.max(...q))));
  const ARROW = ["↑", "→", "↓", "←"];
  return (
    <LabFrame title="Reinforcement learning: Q-learning in a grid world">
      <div className="labgrid">
        <div className="gridworld" style={{ gridTemplateColumns: `repeat(${C}, 1fr)` }}>
          {range(R * C).map((s) => {
            const ch = cell(s);
            const q = Q.current[s];
            const v = Math.max(...q);
            const bg = ch === "#" ? "var(--fg)" : ch === "G" ? "#2d9a4b" : ch === "P" ? "#d1453b" : v >= 0 ? `rgba(45,154,75,${(v / maxQ) * 0.6})` : `rgba(209,69,59,${(-v / maxQ) * 0.6})`;
            return (
              <div key={s} className={"gw " + (greedyPath.has(s) ? "path" : "")} style={{ background: bg }} title={`Q: ${q.map((x) => x.toFixed(2)).join(", ")}`}>
                {ch === "G" ? "goal +10" : ch === "P" ? "pit −10" : ch === "#" ? "" : ch === "S" ? "start" : ep > 0 ? ARROW[q.indexOf(Math.max(...q))] : ""}
                {ch === "." || ch === "S" ? <small>{v.toFixed(1)}</small> : null}
              </div>
            );
          })}
        </div>
        <div className="controls">
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>
              {running ? "⏸ Pause" : "▶ Train"}
            </button>
            <button onClick={() => { setRewards((rw) => [...rw, [ep + 1, episode()] as [number, number]]); setEp(ep + 1); }}>1 episode</button>
            <button onClick={() => { Q.current = range(R * C).map(() => [0, 0, 0, 0]); setEp(0); setRewards([]); setRunning(false); }}>Reset</button>
          </div>
          <Stat label="Episodes" value={ep} />
          <Slider label="α learning rate" value={alpha} min={0.01} max={1} step={0.01} onChange={setAlpha} />
          <Slider label="γ discount (care about the future)" value={gamma} min={0} max={0.999} step={0.001} onChange={setGamma} />
          <Slider label="ε exploration" value={eps} min={0} max={1} step={0.01} onChange={setEps} />
          {rewards.length > 1 && <LineChart series={[{ name: "reward per episode", pts: rewards }]} xLabel="episode" yLabel="reward" height={140} />}
        </div>
      </div>
      <p className="muted small">Q(s,a) ← Q(s,a) + α·[reward + γ·max Q(s′,·) − Q(s,a)]. Arrows show the current best action; outlined cells are the greedy path. With ε = 0 the agent never explores and can get stuck; with γ near 0 it ignores the distant goal.</p>
    </LabFrame>
  );
}

/* ================= Multi-armed bandit ================= */
export function BanditLab() {
  const [eps, setEps] = useState(0.1);
  const [steps, setSteps] = useState(500);
  const [seed, setSeed] = useState(1);
  const means = [0.2, 0.5, 0.35, 0.65, 0.45];
  const best = Math.max(...means);
  const sim = useMemo(() => {
    const run = (pol: "greedy" | "ε-greedy" | "UCB") => {
      const r = rng(seed * 7 + pol.length);
      const n = means.map(() => 0),
        q = means.map(() => 0);
      let regret = 0;
      const curve: [number, number][] = [];
      for (let t = 1; t <= steps; t++) {
        let a: number;
        if (pol === "UCB") a = n.includes(0) ? n.indexOf(0) : q.map((v, i) => v + Math.sqrt((2 * Math.log(t)) / n[i])).reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
        else if (pol === "ε-greedy" && r() < eps) a = Math.floor(r() * means.length);
        else a = q.reduce((bi, v, i, arr) => (v > arr[bi] ? i : bi), 0);
        const rew = r() < means[a] ? 1 : 0;
        n[a]++;
        q[a] += (rew - q[a]) / n[a];
        regret += best - means[a];
        if (t % 5 === 0) curve.push([t, regret]);
      }
      return { curve, q, n };
    };
    return { greedy: run("greedy"), "ε-greedy": run("ε-greedy"), UCB: run("UCB") };
  }, [eps, steps, seed]);
  return (
    <LabFrame title="Explore vs exploit: the multi-armed bandit">
      <div className="labgrid">
        <LineChart series={Object.entries(sim).map(([k, v]) => ({ name: k, pts: v.curve }))} xLabel="pulls" yLabel="total regret (lost reward)" height={220} />
        <div className="controls">
          <Slider label="ε (exploration rate)" value={eps} min={0} max={0.5} step={0.01} onChange={setEps} />
          <Slider label="Pulls" value={steps} min={50} max={3000} step={50} onChange={setSteps} />
          <button onClick={() => setSeed((s) => s + 1)}>Rerun with new luck</button>
          <h5>ε-greedy's estimates vs truth</h5>
          <Bars items={means.map((m, i) => ({ label: `arm ${i + 1} (true ${m})`, value: sim["ε-greedy"].q[i] }))} max={1} />
          <p className="muted small">Pure greedy often locks onto a mediocre arm forever. UCB adds a bonus for arms it is unsure about ("optimism under uncertainty"), so regret grows only slowly.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Contrastive learning ================= */
export function ContrastiveViz() {
  const [temp, setTemp] = useState(0.5);
  const [running, setRunning] = useState(false);
  const K = 4,
    M = 8;
  const init = () => {
    const r = rng(4);
    return range(K * M).map(() => {
      const a = r() * Math.PI * 2;
      return [Math.cos(a), Math.sin(a)];
    });
  };
  const pts = useRef<number[][]>(init());
  const [, force] = useState(0);
  const [it, setIt] = useState(0);
  useLoop(
    running,
    () => {
      const P = pts.current;
      const G = P.map(() => [0, 0]);
      for (let i = 0; i < P.length; i++) {
        const sims = P.map((q, j) => (j === i ? -Infinity : (P[i][0] * q[0] + P[i][1] * q[1]) / temp));
        const w = softmax(sims.map((s) => (isFinite(s) ? s : -1e9)));
        const pos = P.map((_, j) => j !== i && Math.floor(j / M) === Math.floor(i / M));
        const npos = pos.filter(Boolean).length;
        for (let j = 0; j < P.length; j++) {
          if (j === i) continue;
          const coef = (w[j] - (pos[j] ? 1 / npos : 0)) / temp;
          G[i][0] += coef * P[j][0];
          G[i][1] += coef * P[j][1];
        }
      }
      pts.current = P.map((p, i) => {
        const x = p[0] - 0.05 * G[i][0],
          y = p[1] - 0.05 * G[i][1];
        const n = Math.hypot(x, y) || 1;
        return [x / n, y / n];
      });
      setIt((v) => v + 1);
      force((v) => v + 1);
    },
    30,
  );
  const COLS = ["#2a9d8f", "#e76f51", "#2f6fed", "#c9a227"];
  return (
    <LabFrame title="Contrastive learning: pull matches together, push others apart">
      <div className="labgrid">
        <svg viewBox="-1.3 -1.3 2.6 2.6" className="embsvg" aria-label="Embeddings on a circle">
          <circle cx={0} cy={0} r={1} fill="none" className="axis" strokeWidth={0.01} />
          {pts.current.map((p, i) => (
            <circle key={i} cx={p[0]} cy={-p[1]} r={0.05} fill={COLS[Math.floor(i / M)]} opacity={0.85} />
          ))}
        </svg>
        <div className="controls">
          <div className="row">
            <button className="primary" onClick={() => setRunning(!running)}>
              {running ? "⏸ Pause" : "▶ Train"}
            </button>
            <button onClick={() => { pts.current = init(); setIt(0); force((v) => v + 1); }}>Scramble</button>
          </div>
          <Stat label="Steps" value={it} />
          <Slider label="Temperature τ" value={temp} min={0.05} max={2} step={0.05} onChange={setTemp} />
          <p className="small">Each dot is an embedding on the unit circle; colour = which image it came from (positives are augmented views of the same thing). The InfoNCE loss pulls positives together and pushes everything else away. Low τ focuses hard on the closest negatives; high τ treats all negatives alike and clusters form loosely.</p>
        </div>
      </div>
    </LabFrame>
  );
}
