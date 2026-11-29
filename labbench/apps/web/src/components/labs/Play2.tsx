import { useMemo, useState } from "react";
import { makeData, split, accuracy, type P } from "../../lib/datasets";
import { MLP } from "../../lib/nn";
import { rng, gauss, fmt, linspace, range, mean, std } from "../../lib/rng";
import { PlotCanvas } from "../ui/PlotCanvas";
import { LineChart, Bars, Heatmap } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat } from "../ui/Controls";

/* ================= Initialization / normalization: signal through depth ================= */
export function InitDepthLab() {
  const [depth, setDepth] = useState(30);
  const [init, setInit] = useState<"too small (×0.5)" | "Xavier (×1)" | "He (×√2)" | "too big (×2)">("He (×√2)");
  const [act, setAct] = useState<"relu" | "tanh">("relu");
  const [norm, setNorm] = useState(false);
  const [res, setRes] = useState(false);
  const gain = { "too small (×0.5)": 0.5, "Xavier (×1)": 1, "He (×√2)": Math.SQRT2, "too big (×2)": 2 }[init];
  const sim = useMemo(() => {
    const W = 64,
      B = 24;
    const r = rng(7);
    let h = range(B).map(() => range(W).map(() => gauss(r)));
    const stds: [number, number][] = [[0, 1]];
    const dead: [number, number][] = [[0, 0]];
    for (let l = 1; l <= depth; l++) {
      const Wm = range(W).map(() => range(W).map(() => (gauss(r) * gain) / Math.sqrt(W)));
      const next = h.map((x) => {
        let z = Wm.map((row) => row.reduce((s, w, i) => s + w * x[i], 0));
        if (norm) {
          const m = mean(z),
            sd = std(z) + 1e-5;
          z = z.map((v) => (v - m) / sd);
        }
        return z.map((v) => (act === "relu" ? Math.max(0, v) : Math.tanh(v)));
      });
      h = res ? h.map((x, b) => x.map((v, i) => v + next[b][i])) : next;
      const all = h.flat();
      stds.push([l, Math.max(std(all), 1e-12)]);
      dead.push([l, all.filter((v) => Math.abs(v) < 1e-9).length / all.length]);
    }
    return { stds, dead };
  }, [depth, gain, act, norm, res]);
  const final = sim.stds[sim.stds.length - 1][1];
  const verdict = final < 0.01 ? "vanished" : final > 100 ? "exploded" : "healthy";
  return (
    <LabFrame title="Signal strength through a deep network (live, 64-wide layers)">
      <div className="labgrid">
        <div>
          <LineChart series={[{ name: "activation std", pts: sim.stds }]} xLabel="layer" yLabel="activation std (log)" logY height={210} hLines={[{ y: 1, label: "1.0" }]} />
          {act === "relu" && <LineChart series={[{ name: "share of exactly-zero activations", pts: sim.dead, color: "var(--c-loss)" }]} xLabel="layer" yLabel="dead share" yDomain={[0, 1]} height={130} />}
        </div>
        <div className="controls">
          <Slider label="Depth" value={depth} min={2} max={60} step={1} onChange={setDepth} />
          <Select label="Weight scale" value={init} options={["too small (×0.5)", "Xavier (×1)", "He (×√2)", "too big (×2)"] as const} onChange={setInit} />
          <Seg value={act} options={["relu", "tanh"] as const} onChange={setAct} />
          <Toggle label="LayerNorm after every layer" value={norm} onChange={setNorm} />
          <Toggle label="Residual connections (x + f(x))" value={res} onChange={setRes} />
          <Stat label={`Signal at layer ${depth}`} value={fmt(final, 3) + " (" + verdict + ")"} tone={verdict === "healthy" ? "ok" : "bad"} />
          <p className="muted small">Try it: He scale with ReLU stays near 1. Move to ×0.5 and the signal vanishes layer by layer; ×2 explodes. Then switch LayerNorm or residuals on: both rescue the bad settings. For tanh, Xavier (×1) is the right choice.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Loss functions: fit a line with outliers ================= */
type LossName = "MSE" | "MAE" | "Huber" | "Pinball (quantile)";
export function LossFitLab({ start = "MSE" }: { start?: LossName }) {
  const [loss, setLoss] = useState<LossName>(start);
  const [outliers, setOutliers] = useState(3);
  const [delta, setDelta] = useState(2);
  const [q, setQ] = useState(0.9);
  const [noise, setNoise] = useState(1.5);
  const data = useMemo(() => {
    const r = rng(4);
    const pts = range(40).map((i) => {
      const x = (i / 39) * 10;
      return { x, y: 2 * x + 1 + gauss(r) * noise };
    });
    for (let k = 0; k < outliers; k++) pts[30 + k] = { x: pts[30 + k].x, y: pts[30 + k].y - 28 };
    return pts;
  }, [outliers, noise]);
  // MSE has a closed form; the others use (sub)gradient descent on x centred at 5 for stability.
  const fitC = (kind: LossName) => {
    const n = data.length;
    if (kind === "MSE") {
      const mx = mean(data.map((p) => p.x)),
        my = mean(data.map((p) => p.y));
      const m0 = data.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0) / data.reduce((s, p) => s + (p.x - mx) ** 2, 0);
      return { m: m0, b: my - m0 * mx };
    }
    let m = 2,
      c = mean(data.map((p) => p.y)); // y = m (x−5) + c
    for (let t = 0; t < 4000; t++) {
      const lr = 0.1 / (1 + t / 100);
      let gm = 0,
        gc = 0;
      for (const p of data) {
        const e = m * (p.x - 5) + c - p.y;
        const g = kind === "MAE" ? Math.sign(e) : kind === "Huber" ? (Math.abs(e) <= delta ? e : delta * Math.sign(e)) : e > 0 ? 1 - q : -q;
        gm += (g * (p.x - 5)) / n;
        gc += g / n;
      }
      m -= lr * gm;
      c -= lr * gc;
    }
    return { m, b: c - 5 * m };
  };
  const lines = (["MSE", "MAE", "Huber", "Pinball (quantile)"] as LossName[]).map((k) => ({ k, ...fitC(k) }));
  const sel = lines.find((l) => l.k === loss)!;
  const COL: Record<LossName, string> = { MSE: "#d1453b", MAE: "#2f6fed", Huber: "#2d9a4b", "Pinball (quantile)": "#9b5de5" };
  const xs = [0, 10];
  return (
    <LabFrame title="Same data, different loss, different line">
      <div className="labgrid">
        <LineChart
          series={[
            { name: "data", dots: true, pts: data.map((p) => [p.x, p.y]), color: "var(--muted)" },
            { name: "truth y = 2x+1", pts: xs.map((x) => [x, 2 * x + 1] as [number, number]), dashed: true, color: "var(--fg)" },
            ...lines.filter((l) => l.k === loss || l.k === "MSE").map((l) => ({ name: l.k, color: COL[l.k], pts: xs.map((x) => [x, l.m * x + l.b] as [number, number]) })),
          ]}
          xLabel="x"
          yLabel="y"
          yDomain={[-30, 30]}
          height={260}
        />
        <div className="controls">
          <Select label="Loss to fit" value={loss} options={["MSE", "MAE", "Huber", "Pinball (quantile)"] as LossName[]} onChange={setLoss} />
          <Slider label="Corrupted labels (outliers)" value={outliers} min={0} max={10} step={1} onChange={setOutliers} />
          <Slider label="Noise" value={noise} min={0} max={4} step={0.1} onChange={setNoise} />
          {loss === "Huber" && <Slider label="Huber δ (quadratic below, linear above)" value={delta} min={0.2} max={8} step={0.1} onChange={setDelta} />}
          {loss === "Pinball (quantile)" && <Slider label="Quantile q (0.9 = fit the upper envelope)" value={q} min={0.05} max={0.95} step={0.05} onChange={setQ} />}
          <div className="stats">
            <Stat label="MSE line: slope / intercept" value={`${fmt(lines[0].m)} / ${fmt(lines[0].b)}`} tone={Math.abs(lines[0].m - 2) > 0.5 ? "bad" : "ok"} />
            <Stat label={`${loss} line`} value={`${fmt(sel.m)} / ${fmt(sel.b)}`} tone={loss !== "Pinball (quantile)" && Math.abs(sel.m - 2) < 0.4 ? "ok" : undefined} />
            <Stat label="Truth" value="2 / 1" />
          </div>
          <p className="muted small">Add outliers: MSE (red) swings toward them, MAE and Huber barely move. Switch to pinball and slide q: the line becomes the 5th–95th percentile of the data instead of its centre, which is how you build prediction intervals or asymmetric-cost forecasts.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Scaling laws: allocate a compute budget ================= */
const Lchin = (n: number, d: number) => 1.69 + 406.4 / n ** 0.34 + 410.7 / d ** 0.28; // n, d in raw counts
export function ScalingLab() {
  const [logC, setLogC] = useState(23);
  const [logN, setLogN] = useState(10.5);
  const C = 10 ** logC;
  const curve = useMemo(() => linspace(7, 12.5, 90).map((ln) => [ln, Lchin(10 ** ln, C / (6 * 10 ** ln))] as [number, number]), [C]);
  const best = curve.reduce((a, b) => (b[1] < a[1] ? b : a));
  const N = 10 ** logN,
    D = C / (6 * N);
  const here = Lchin(N, D);
  const frontier = linspace(18, 26, 20).map((lc) => {
    const cc = 10 ** lc;
    const b = linspace(6, 13, 140).map((ln) => [ln, Lchin(10 ** ln, cc / (6 * 10 ** ln))] as [number, number]).reduce((a, b2) => (b2[1] < a[1] ? b2 : a));
    return { lc, ln: b[0], ld: Math.log10(cc / (6 * 10 ** b[0])), loss: b[1] };
  });
  return (
    <LabFrame title="Spend a fixed compute budget: bigger model or more data?">
      <div className="labgrid">
        <div>
          <LineChart series={[{ name: "loss at this budget", pts: curve }]} xLabel="log10(parameters)" yLabel="predicted loss" vLines={[{ x: best[0], label: "optimum" }, { x: logN, label: "you" }]} height={220} />
          <LineChart series={[{ name: "optimal log10(params)", pts: frontier.map((f) => [f.lc, f.ln] as [number, number]) }, { name: "optimal log10(tokens)", pts: frontier.map((f) => [f.lc, f.ld] as [number, number]), color: "var(--c-data)" }]} xLabel="log10(compute, FLOPs)" yLabel="log10" height={170} vLines={[{ x: logC, label: "budget" }]} />
        </div>
        <div className="controls">
          <Slider label="Compute budget (log10 FLOPs)" value={logC} min={18} max={26} step={0.1} onChange={setLogC} />
          <Slider label="Your model size (log10 params)" value={logN} min={7} max={12.5} step={0.05} onChange={setLogN} />
          <div className="stats">
            <Stat label="Parameters" value={fmt(N / 1e9, 2) + " B"} />
            <Stat label="Tokens affordable" value={fmt(D / 1e9, 1) + " B"} />
            <Stat label="Tokens per parameter" value={fmt(D / N, 1)} tone={D / N < 10 ? "warn" : "ok"} />
            <Stat label="Your loss" value={fmt(here, 3)} />
            <Stat label="Best possible at this budget" value={fmt(best[1], 3) + " @ " + fmt(10 ** best[0] / 1e9, 2) + " B"} />
            <Stat label="Wasted vs optimum" value={fmt(here - best[1], 3)} tone={here - best[1] > 0.05 ? "bad" : "ok"} />
          </div>
          <p className="muted small">Compute ≈ 6·N·D. Slide model size left and right at a fixed budget: too small wastes compute on too many tokens, too big starves the model of data. The optimum moves up as the budget grows (lower chart). Constants from Hoffmann et al. 2022.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= KV cache: what is recomputed? ================= */
export function KVCacheLab() {
  const [P0, setP] = useState(24);
  const [G, setG] = useState(24);
  const [t, setT] = useState(6);
  const [cache, setCache] = useState(true);
  const [layers, setLayers] = useState(32);
  const [kvh, setKvh] = useState(8);
  const stepsAll = range(G + 1).map((i) => i);
  const costNo = stepsAll.map((i) => (i === 0 ? P0 : P0 + i)); // tokens pushed through the network at step i
  const costYes = stepsAll.map((i) => (i === 0 ? P0 : 1));
  const cum = (a: number[]) => a.reduce<number[]>((s, v) => [...s, (s[s.length - 1] ?? 0) + v], []);
  const cn = cum(costNo),
    cy = cum(costYes);
  const tt = Math.min(t, G);
  const total = P0 + tt;
  const cells = range(Math.min(total, 80));
  const kvMB = (2 * layers * kvh * 128 * (P0 + G) * 2) / 1e6;
  return (
    <LabFrame title="KV cache: generate token by token">
      <div className="kvgrid" aria-label="Tokens processed at the chosen step">
        {cells.map((i) => {
          const isNew = i === total - 1;
          const computed = cache ? isNew || (tt === 0 && i < P0) : true;
          return <span key={i} className={"kvcell " + (i < P0 ? "prompt " : "gen ") + (computed ? "hot" : "reuse")} title={`token ${i + 1}`} />;
        })}
      </div>
      <p className="small">
        Step {tt}: the model must produce token {total + 1}. {cache ? <>Only the <b>newest token</b> (orange) is computed; the other {total - 1} tokens' keys and values are read from the cache (grey).</> : <>Without a cache <b>all {total} tokens</b> are recomputed (orange).</>}
      </p>
      <div className="labgrid">
        <div>
          <LineChart series={[{ name: "no cache", pts: cn.map((v, i) => [i, v] as [number, number]), color: "var(--c-model)" }, { name: "with cache", pts: cy.map((v, i) => [i, v] as [number, number]), color: "var(--c-data)" }]} xLabel="generated tokens" yLabel="cumulative token-forwards" vLines={[{ x: tt }]} height={200} />
        </div>
        <div className="controls">
          <Slider label="Prompt length" value={P0} min={4} max={80} step={1} onChange={setP} />
          <Slider label="Tokens to generate" value={G} min={1} max={80} step={1} onChange={(v) => { setG(v); setT((x) => Math.min(x, v)); }} />
          <Slider label="Step to inspect" value={tt} min={0} max={G} step={1} onChange={setT} />
          <Toggle label="Use KV cache" value={cache} onChange={setCache} />
          <Slider label="Layers" value={layers} min={8} max={80} step={1} onChange={setLayers} />
          <Slider label="KV heads" value={kvh} min={1} max={64} step={1} onChange={setKvh} />
          <div className="stats">
            <Stat label="Work without cache" value={cn[cn.length - 1]} />
            <Stat label="Work with cache" value={cy[cy.length - 1]} tone="ok" />
            <Stat label="Speed-up" value={fmt(cn[cn.length - 1] / cy[cy.length - 1], 1) + "×"} />
            <Stat label="Cache memory (fp16, head dim 128)" value={fmt(kvMB, 1) + " MB"} />
          </div>
          <p className="muted small">The cache trades memory for speed: work becomes linear instead of quadratic in length. Lower "KV heads" (grouped-query attention) shrinks the memory directly.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= LoRA: low-rank structure ================= */
function topSVD(M: number[][], k: number) {
  // deflated power iteration; returns approximation sum_i s_i u_i v_i^T
  const n = M.length,
    m = M[0].length;
  let R = M.map((r) => [...r]);
  const out = range(n).map(() => new Array(m).fill(0));
  const rr = rng(3);
  for (let c = 0; c < k; c++) {
    let v = range(m).map(() => gauss(rr));
    let s = 0,
      u: number[] = [];
    for (let it = 0; it < 40; it++) {
      u = R.map((row) => row.reduce((a, x, j) => a + x * v[j], 0));
      const nu = Math.hypot(...u) || 1;
      u = u.map((x) => x / nu);
      v = range(m).map((j) => R.reduce((a, row, i) => a + row[j] * u[i], 0));
      s = Math.hypot(...v) || 1;
      v = v.map((x) => x / s);
    }
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      out[i][j] += s * u[i] * v[j];
      R[i][j] -= s * u[i] * v[j];
    }
  }
  return out;
}
export function LoRALab() {
  const [trueRank, setTrueRank] = useState(4);
  const [noise, setNoise] = useState(0.15);
  const [r, setR] = useState(4);
  const N = 28;
  const M = useMemo(() => {
    const g = rng(11);
    const A = range(N).map(() => range(trueRank).map(() => gauss(g)));
    const B = range(trueRank).map(() => range(N).map(() => gauss(g)));
    return range(N).map((i) => range(N).map((j) => A[i].reduce((s, a, k) => s + a * B[k][j], 0) / Math.sqrt(trueRank) + gauss(g) * noise));
  }, [trueRank, noise]);
  const errs = useMemo(() => range(13).map((k) => {
    if (k === 0) return [0, 1] as [number, number];
    const ap = topSVD(M, k);
    let num2 = 0,
      den = 0;
    M.forEach((row, i) => row.forEach((v, j) => { num2 += (v - ap[i][j]) ** 2; den += v * v; }));
    return [k, Math.sqrt(num2 / den)] as [number, number];
  }), [M]);
  const approx = useMemo(() => topSVD(M, r), [M, r]);
  const e = errs[Math.min(r, 12)][1];
  const full = N * N,
    lora = 2 * N * r;
  return (
    <LabFrame title="Why LoRA works: weight updates are low-rank">
      <div className="convwrap">
        <div>
          <small className="muted">The "weight update" ΔW (28×28)</small>
          <Heatmap data={M} diverging showValues={false} />
        </div>
        <div>
          <small className="muted">Rank-{r} approximation B·A</small>
          <Heatmap data={approx} diverging showValues={false} />
        </div>
        <div>
          <small className="muted">What is left over</small>
          <Heatmap data={M.map((row, i) => row.map((v, j) => v - approx[i][j]))} diverging showValues={false} />
        </div>
      </div>
      <div className="labgrid">
        <LineChart series={[{ name: "relative error", pts: errs }]} xLabel="LoRA rank r" yLabel="error" vLines={[{ x: r, label: "r" }, { x: trueRank, label: "true rank" }]} yDomain={[0, 1]} height={180} />
        <div className="controls">
          <Slider label="Rank r of the adapter" value={r} min={1} max={12} step={1} onChange={setR} />
          <Slider label="True rank of the change" value={trueRank} min={1} max={10} step={1} onChange={setTrueRank} />
          <Slider label="Unstructured noise" value={noise} min={0} max={0.6} step={0.01} onChange={setNoise} />
          <div className="stats">
            <Stat label="Approximation error" value={(e * 100).toFixed(1) + "%"} tone={e < 0.25 ? "ok" : "warn"} />
            <Stat label="Parameters: full ΔW" value={full} />
            <Stat label="Parameters: LoRA (2·d·r)" value={lora} tone="ok" />
            <Stat label="Saved" value={((1 - lora / full) * 100).toFixed(0) + "%"} />
          </div>
          <p className="muted small">When the true change has rank 4, rank-4 captures almost all of it with a fraction of the parameters (the error curve drops sharply and then flattens at the noise floor). Real fine-tuning updates behave similarly, which is why r = 8–32 is enough for 4096-wide layers.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Transfer learning on a shifted task ================= */
function rotate(pts: P[], deg: number): P[] {
  const a = (deg * Math.PI) / 180;
  return pts.map((p) => ({ ...p, x: p.x * Math.cos(a) - p.y * Math.sin(a), y: p.x * Math.sin(a) + p.y * Math.cos(a) }));
}
export function TransferLab() {
  const [shift, setShift] = useState(25);
  const [nLab, setNLab] = useState(16);
  const [epochs, setEpochs] = useState(150);
  const [view, setView] = useState<"scratch" | "frozen features" | "fine-tune all">("fine-tune all");
  const pre = useMemo(() => {
    const A = makeData("moons", 300, 0.12, 2);
    const m = new MLP([2, 16, 16, 1], "tanh", "sigmoid", 5);
    const X = A.map((p) => [p.x, p.y]),
      Y = A.map((p) => p.c);
    for (let e = 0; e < 500; e++) m.train(X, Y, 0.03, "adam");
    return m;
  }, []);
  const { few, test } = useMemo(() => {
    const B = rotate(makeData("moons", 400, 0.12, 9), shift);
    return { few: B.slice(0, nLab), test: B.slice(100) };
  }, [shift, nLab]);
  const nets = useMemo(() => {
    const X = few.map((p) => [p.x, p.y]),
      Y = few.map((p) => p.c);
    const clone = () => {
      const m = new MLP([2, 16, 16, 1], "tanh", "sigmoid", 5);
      m.W = pre.W.map((M) => M.map((r) => [...r]));
      m.B = pre.B.map((r) => [...r]);
      return m;
    };
    const scratch = new MLP([2, 16, 16, 1], "tanh", "sigmoid", 77);
    const frozen = clone();
    frozen.frozen = 2;
    const full = clone();
    for (let e = 0; e < epochs; e++) {
      scratch.train(X, Y, 0.03, "adam");
      frozen.train(X, Y, 0.03, "adam");
      full.train(X, Y, 0.01, "adam");
    }
    return { scratch, "frozen features": frozen, "fine-tune all": full, none: pre };
  }, [few, epochs, pre]);
  const acc = (m: MLP) => accuracy(test, (x, y) => m.predict([x, y]));
  const m = nets[view];
  return (
    <LabFrame title="Transfer to a rotated version of the task with few labels">
      <div className="labgrid">
        <div>
          <PlotCanvas points={few} testPoints={test.slice(0, 80)} predict={(x, y) => m.predict([x, y])} size={290} res={40} />
          <p className="muted small">Filled dots: your {nLab} labelled examples. White rings: test points. Background: the {view} model.</p>
        </div>
        <div className="controls">
          <Seg value={view} options={["scratch", "frozen features", "fine-tune all"] as const} onChange={setView} />
          <Slider label="Labelled target examples" value={nLab} min={4} max={80} step={2} onChange={setNLab} />
          <Slider label="Task shift (rotation of the data)" value={shift} min={0} max={90} step={5} unit="°" onChange={setShift} />
          <Slider label="Fine-tuning epochs" value={epochs} min={10} max={400} step={10} onChange={setEpochs} />
          <Bars
            items={[
              { label: "pretrained, no tuning", value: acc(pre) },
              { label: "scratch", value: acc(nets.scratch), color: "var(--c-model)" },
              { label: "frozen features", value: acc(nets["frozen features"]), color: "var(--c-data)" },
              { label: "fine-tune all", value: acc(nets["fine-tune all"]), color: "var(--c-loss)" },
            ]}
            max={1}
            digits={2}
          />
          <p className="muted small">Pretrained on upright moons. With few labels, reusing the pretrained layers beats starting from scratch. As the shift grows, frozen features get worse and full fine-tuning is needed. With 80 labels scratch catches up.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Seed variance: is it a real improvement? ================= */
export function SeedVarianceLab() {
  const [hA, setHA] = useState(4);
  const [hB, setHB] = useState(6);
  const [seeds, setSeeds] = useState(8);
  const [cherry, setCherry] = useState(false);
  const [ran, setRan] = useState<null | { a: number[]; b: number[] }>(null);
  const run = () => {
    const D = makeData("moons", 160, 0.3, 1);
    const { train, test } = split(D, 0.5, 3);
    const X = train.map((p) => [p.x, p.y]),
      Y = train.map((p) => p.c);
    const one = (h: number, seed: number) => {
      const m = new MLP([2, h, 1], "tanh", "sigmoid", 100 + seed);
      for (let e = 0; e < 120; e++) m.train(X, Y, 0.03, "adam");
      return accuracy(test, (x, y) => m.predict([x, y]));
    };
    setRan({ a: range(seeds).map((s) => one(hA, s)), b: range(seeds).map((s) => one(hB, s)) });
  };
  const stat = useMemo(() => {
    if (!ran) return null;
    const diff = mean(ran.b) - mean(ran.a);
    const pooled = [...ran.a, ...ran.b];
    const r = rng(5);
    let cnt = 0;
    const N = 4000;
    for (let i = 0; i < N; i++) {
      const p = [...pooled];
      for (let k = p.length - 1; k > 0; k--) {
        const j = Math.floor(r() * (k + 1));
        [p[k], p[j]] = [p[j], p[k]];
      }
      if (Math.abs(mean(p.slice(seeds)) - mean(p.slice(0, seeds))) >= Math.abs(diff)) cnt++;
    }
    return { diff, p: cnt / N };
  }, [ran, seeds]);
  return (
    <LabFrame title="Is B really better than A? Run several seeds">
      <div className="labgrid">
        <div>
          {ran ? (
            <LineChart
              series={[
                { name: `A (${hA} hidden)`, dots: true, color: "var(--c-data)", pts: ran.a.map((v, i) => [i + 0.9, v] as [number, number]) },
                { name: `B (${hB} hidden)`, dots: true, color: "var(--c-model)", pts: ran.b.map((v, i) => [i + 1.1, v] as [number, number]) },
              ]}
              hLines={[{ y: mean(ran.a), label: "mean A", color: "var(--c-data)" }, { y: mean(ran.b), label: "mean B", color: "var(--c-model)" }]}
              xLabel="seed"
              yLabel="test accuracy"
              height={230}
            />
          ) : (
            <p className="muted">Press "Run experiment" to train both configurations with several random seeds.</p>
          )}
        </div>
        <div className="controls">
          <Slider label="Hidden units, A" value={hA} min={2} max={16} step={1} onChange={setHA} />
          <Slider label="Hidden units, B" value={hB} min={2} max={16} step={1} onChange={setHB} />
          <Slider label="Seeds per configuration" value={seeds} min={1} max={15} step={1} onChange={setSeeds} />
          <button className="primary" onClick={run}>
            Run experiment
          </button>
          <Toggle label="Report only the best seed of each (cherry-picking)" value={cherry} onChange={setCherry} />
          {ran && stat && (
            <div className="stats">
              <Stat label="Mean A ± std" value={`${(mean(ran.a) * 100).toFixed(1)} ± ${(std(ran.a) * 100).toFixed(1)}%`} />
              <Stat label="Mean B ± std" value={`${(mean(ran.b) * 100).toFixed(1)} ± ${(std(ran.b) * 100).toFixed(1)}%`} />
              <Stat label={cherry ? "Cherry-picked gain" : "Honest gain (B − A)"} value={((cherry ? Math.max(...ran.b) - Math.max(...ran.a) : stat.diff) * 100).toFixed(1) + " pts"} tone={cherry ? "warn" : undefined} />
              <Stat label="Permutation p-value" value={stat.p.toFixed(3)} tone={stat.p < 0.05 ? "ok" : "warn"} />
            </div>
          )}
          <p className="muted small">With 1–2 seeds almost any difference looks real. With more seeds you see the spread, and the p-value says how often a gap this big appears when the two configurations are really identical. Cherry-picking the best seed always inflates the gain.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ================= Deployment: which variant fits the device? ================= */
const VARIANTS = [
  { name: "fp32 original", mb: 96, acc: 0.912, ops: 1.0 },
  { name: "fp16", mb: 48, acc: 0.912, ops: 0.7 },
  { name: "int8 (PTQ)", mb: 24, acc: 0.908, ops: 0.35 },
  { name: "int4", mb: 12.5, acc: 0.893, ops: 0.3 },
  { name: "pruned 50% + int8", mb: 14, acc: 0.9, ops: 0.25 },
  { name: "distilled small fp32", mb: 22, acc: 0.896, ops: 0.3 },
  { name: "distilled small int8", mb: 5.5, acc: 0.889, ops: 0.09 },
];
const DEVICES: Record<string, { ram: number; gops: number }> = {
  "ESP32-S3 (8 MB PSRAM)": { ram: 8, gops: 0.4 },
  "Raspberry Pi 5": { ram: 3000, gops: 25 },
  "Phone NPU": { ram: 2000, gops: 800 },
  "Laptop CPU": { ram: 8000, gops: 120 },
};
export function DeployParetoLab() {
  const [dev, setDev] = useState("Raspberry Pi 5");
  const [maxLat, setMaxLat] = useState(100);
  const [minAcc, setMinAcc] = useState(0.88);
  const D = DEVICES[dev];
  const rows = VARIANTS.map((v) => {
    const lat = (v.ops * 2.0) / D.gops * 1000; // base model ≈ 2 GFLOP/inference
    const fits = v.mb * 1.3 < D.ram;
    return { ...v, lat, fits, ok: fits && lat <= maxLat && v.acc >= minAcc };
  });
  const best = rows.filter((r) => r.ok).sort((a, b) => b.acc - a.acc)[0];
  return (
    <LabFrame title="Pick the model variant that fits the device">
      <div className="labgrid">
        <div>
          <LineChart
            series={rows.map((r, i) => ({ name: r.name, dots: true, color: r.ok ? "var(--ok)" : "var(--bad)", pts: [[Math.log10(Math.max(r.lat, 0.01)), r.acc] as [number, number]] }))}
            vLines={[{ x: Math.log10(maxLat), label: "latency limit" }]}
            hLines={[{ y: minAcc, label: "accuracy floor" }]}
            xLabel="log10(latency ms)"
            yLabel="accuracy"
            height={230}
          />
          <p className="muted small">Green points satisfy every constraint. Red fails memory, speed or accuracy.</p>
        </div>
        <div className="controls">
          <Select label="Target device" value={dev} options={Object.keys(DEVICES)} onChange={setDev} />
          <Slider label="Max latency" value={maxLat} min={1} max={2000} log unit="ms" onChange={setMaxLat} />
          <Slider label="Min accuracy" value={minAcc} min={0.85} max={0.92} step={0.002} onChange={setMinAcc} />
          <table className="mini">
            <thead>
              <tr>
                <th>variant</th>
                <th>MB</th>
                <th>acc</th>
                <th>ms</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name} className={r.ok ? "ok" : "bad"}>
                  <td>{r.name}</td>
                  <td>{r.mb}</td>
                  <td>{r.acc}</td>
                  <td>{fmt(r.lat, r.lat < 10 ? 2 : 0)}</td>
                  <td>{r.ok ? (r === best ? "★ best" : "ok") : !r.fits ? "no RAM" : r.lat > maxLat ? "too slow" : "too inaccurate"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small">{best ? <>Recommended: <b>{best.name}</b> ({best.mb} MB, {(best.acc * 100).toFixed(1)}%, ~{fmt(best.lat, 1)} ms).</> : "Nothing satisfies all constraints: relax one, change device, or shrink the model further."}</p>
          <p className="muted small">Illustrative numbers for a ~2 GFLOP vision model (memory includes a 30% working-memory overhead). Measure on your own device.</p>
        </div>
      </div>
    </LabFrame>
  );
}
