import { useMemo, useRef, useState, useEffect } from "react";
import { makeData, type P } from "../../lib/datasets";
import { polyfit, polyval, pca2, buildTree, predictTree } from "../../lib/classic";
import { rng, gauss, mean, std, fmt, linspace, shuffle, sigmoid, range } from "../../lib/rng";
import { PlotCanvas, DOM } from "../ui/PlotCanvas";
import { LineChart, Bars } from "../ui/Chart";
import { LabFrame, Slider, Seg, Toggle, Stat, useLoop } from "../ui/Controls";

/* ---------------- k-means ---------------- */
export function KMeansLab() {
  const [trueK, setTrueK] = useState(4);
  const [k, setK] = useState(3);
  const [init, setInit] = useState<"random" | "k-means++">("random");
  const [seed, setSeed] = useState(1);
  const data = useMemo(() => {
    const r = rng(10 + trueK);
    const centers = range(trueK).map(() => [r() * 1.6 - 0.8, r() * 1.6 - 0.8]);
    return range(240).map((i) => {
      const c = centers[i % trueK];
      return { x: c[0] + gauss(r) * 0.14, y: c[1] + gauss(r) * 0.14, c: 0 } as P;
    });
  }, [trueK]);
  const initC = (kk: number, s: number) => {
    const r = rng(s);
    if (init === "random") return range(kk).map(() => ({ x: r() * 2 - 1, y: r() * 2 - 1 }));
    const C = [data[Math.floor(r() * data.length)]];
    while (C.length < kk) {
      const d = data.map((p) => Math.min(...C.map((c) => (c.x - p.x) ** 2 + (c.y - p.y) ** 2)));
      const tot = d.reduce((a, b) => a + b, 0);
      let t = r() * tot,
        i = 0;
      while (t > d[i] && i < d.length - 1) t -= d[i++];
      C.push(data[i]);
    }
    return C.map((c) => ({ x: c.x, y: c.y }));
  };
  const [cents, setCents] = useState(() => initC(k, seed));
  const [assign, setAssign] = useState<number[]>([]);
  const [phase, setPhase] = useState<"assign" | "update">("assign");
  const [iters, setIters] = useState(0);
  useEffect(() => {
    setCents(initC(k, seed));
    setAssign([]);
    setPhase("assign");
    setIters(0);
  }, [k, seed, init, data]);
  const nearest = (p: { x: number; y: number }, C: { x: number; y: number }[]) => {
    let b = 0,
      bd = Infinity;
    C.forEach((c, i) => {
      const d = (c.x - p.x) ** 2 + (c.y - p.y) ** 2;
      if (d < bd) {
        bd = d;
        b = i;
      }
    });
    return b;
  };
  const step = () => {
    if (phase === "assign") {
      setAssign(data.map((p) => nearest(p, cents)));
      setPhase("update");
    } else {
      setCents(cents.map((c, i) => {
        const mem = data.filter((_, j) => assign[j] === i);
        return mem.length ? { x: mean(mem.map((m) => m.x)), y: mean(mem.map((m) => m.y)) } : c;
      }));
      setPhase("assign");
      setIters((n) => n + 1);
    }
  };
  const inertia = assign.length ? data.reduce((s, p, i) => s + (p.x - cents[assign[i]].x) ** 2 + (p.y - cents[assign[i]].y) ** 2, 0) : NaN;
  const elbow = useMemo(
    () =>
      range(8).map((kk0) => {
        const kk = kk0 + 1;
        let C = initC(kk, 99);
        let A: number[] = [];
        for (let it = 0; it < 15; it++) {
          A = data.map((p) => nearest(p, C));
          C = C.map((c, i) => {
            const m = data.filter((_, j) => A[j] === i);
            return m.length ? { x: mean(m.map((q) => q.x)), y: mean(m.map((q) => q.y)) } : c;
          });
        }
        return [kk, data.reduce((s, p, i) => s + (p.x - C[A[i]].x) ** 2 + (p.y - C[A[i]].y) ** 2, 0)] as [number, number];
      }),
    [data, init],
  );
  const COLS = ["#2a9d8f", "#e76f51", "#2f6fed", "#c9a227", "#9b5de5", "#d1453b", "#6a994e", "#555"];
  return (
    <LabFrame title="k-means, step by step">
      <div className="labgrid">
        <div>
          <PlotCanvas
            points={[]}
            extra={(ctx, toPx) => {
              data.forEach((p, i) => {
                const [x, y] = toPx(p.x, p.y);
                ctx.fillStyle = assign.length ? COLS[assign[i] % 8] : "#999";
                ctx.beginPath();
                ctx.arc(x, y, 3.5, 0, 7);
                ctx.fill();
              });
              cents.forEach((c, i) => {
                const [x, y] = toPx(c.x, c.y);
                ctx.fillStyle = COLS[i % 8];
                ctx.strokeStyle = "#000";
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(x, y - 9);
                ctx.lineTo(x + 8, y + 6);
                ctx.lineTo(x - 8, y + 6);
                ctx.closePath();
                ctx.fill();
                ctx.stroke();
              });
            }}
          />
        </div>
        <div className="controls">
          <Slider label="Real clusters in data" value={trueK} min={2} max={6} step={1} onChange={setTrueK} />
          <Slider label="k (clusters to find)" value={k} min={1} max={8} step={1} onChange={setK} />
          <Seg value={init} options={["random", "k-means++"] as const} onChange={setInit} />
          <div className="row">
            <button className="primary" onClick={step}>
              Next: {phase === "assign" ? "assign points to nearest centroid" : "move centroids to the mean"}
            </button>
            <button onClick={() => setSeed((s) => s + 1)}>New random start</button>
          </div>
          <div className="stats">
            <Stat label="Iterations" value={iters} />
            <Stat label="Inertia (total squared distance)" value={isNaN(inertia) ? "–" : inertia.toFixed(2)} />
          </div>
          <LineChart series={[{ name: "inertia", pts: elbow }]} xLabel="k" yLabel="inertia" height={150} vLines={[{ x: trueK, label: "true k" }]} />
          <p className="muted small">The "elbow" is where adding clusters stops helping much.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- PCA ---------------- */
export function PCAViz() {
  const [corr, setCorr] = useState(0.8);
  const [angle, setAngle] = useState(0);
  const data = useMemo(() => {
    const r = rng(6);
    return range(150).map(() => {
      const a = gauss(r),
        b = gauss(r);
      const x = a * 0.45;
      const y = (corr * a + Math.sqrt(1 - corr * corr) * b) * 0.45;
      return { x, y, c: 0 } as P;
    });
  }, [corr]);
  const pc = pca2(data);
  const ux = Math.cos(angle),
    uy = Math.sin(angle);
  const proj = data.map((p) => (p.x - pc.mx) * ux + (p.y - pc.my) * uy);
  const varCap = mean(proj.map((v) => v * v));
  const total = pc.cov[0] + pc.cov[2];
  return (
    <LabFrame title="PCA: find the direction of most variance">
      <div className="labgrid">
        <PlotCanvas
          points={[]}
          extra={(ctx, toPx) => {
            const [ax, ay] = toPx(pc.mx - ux * 2, pc.my - uy * 2);
            const [bx, by] = toPx(pc.mx + ux * 2, pc.my + uy * 2);
            ctx.strokeStyle = "#e76f51";
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
            ctx.stroke();
            data.forEach((p, i) => {
              const [px, py] = toPx(p.x, p.y);
              const [qx, qy] = toPx(pc.mx + proj[i] * ux, pc.my + proj[i] * uy);
              ctx.strokeStyle = "rgba(128,128,128,.35)";
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(px, py);
              ctx.lineTo(qx, qy);
              ctx.stroke();
              ctx.fillStyle = "#2a9d8f";
              ctx.beginPath();
              ctx.arc(px, py, 3, 0, 7);
              ctx.fill();
              ctx.fillStyle = "#e76f51";
              ctx.beginPath();
              ctx.arc(qx, qy, 2, 0, 7);
              ctx.fill();
            });
          }}
        />
        <div className="controls">
          <Slider label="Correlation in data" value={corr} min={0} max={0.99} step={0.01} onChange={setCorr} />
          <Slider label="Projection direction (degrees)" value={(angle * 180) / Math.PI} min={-90} max={90} step={1} onChange={(d) => setAngle((d * Math.PI) / 180)} />
          <button className="primary" onClick={() => setAngle(pc.angle)}>
            Snap to principal component 1
          </button>
          <div className="stats">
            <Stat label="Variance kept on this line" value={((varCap / total) * 100).toFixed(1) + "%"} />
            <Stat label="PC1 keeps" value={((pc.l1 / total) * 100).toFixed(1) + "%"} />
          </div>
          <p className="muted small">Grey lines are the information you throw away when you squash 2D to 1D. PCA picks the line that keeps the most spread (and loses the least).</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- bias / variance ---------------- */
export function BiasVarianceLab() {
  const [deg, setDeg] = useState(3);
  const [lambda, setLambda] = useState(0);
  const [nPts, setNPts] = useState(20);
  const [noise, setNoise] = useState(0.25);
  const [ghosts, setGhosts] = useState(false);
  const truth = (x: number) => Math.sin(2.5 * x);
  const sample = (seed: number) => {
    const r = rng(seed);
    const xs = range(nPts).map(() => r() * 2 - 1);
    return { xs, ys: xs.map((x) => truth(x) + gauss(r) * noise) };
  };
  const tr = useMemo(() => sample(1), [nPts, noise]);
  const te = useMemo(() => {
    const r = rng(77);
    const xs = range(200).map(() => r() * 2 - 1);
    return { xs, ys: xs.map((x) => truth(x) + gauss(r) * noise) };
  }, [noise]);
  const mse = (c: number[], d: { xs: number[]; ys: number[] }) => mean(d.xs.map((x, i) => (polyval(c, x) - d.ys[i]) ** 2));
  const c = polyfit(tr.xs, tr.ys, deg, lambda);
  const grid = linspace(-1, 1, 120);
  const sweep = range(16).map((d) => {
    const cc = polyfit(tr.xs, tr.ys, d, lambda);
    return { d, tr: mse(cc, tr), te: mse(cc, te) };
  });
  const ghostFits = ghosts ? range(8).map((s) => polyfit(sample(100 + s).xs, sample(100 + s).ys, deg, lambda)) : [];
  return (
    <LabFrame title="Underfitting vs overfitting">
      <div className="labgrid">
        <div>
          <LineChart
            series={[
              { name: "truth", pts: grid.map((x) => [x, truth(x)]), dashed: true, color: "var(--muted)" },
              ...ghostFits.map((g, i) => ({ name: "refit " + i, pts: grid.map((x) => [x, polyval(g, x)] as [number, number]), color: "rgba(155,93,229,.35)", width: 1 })),
              { name: "model", pts: grid.map((x) => [x, polyval(c, x)]), color: "var(--c-model)" },
              { name: "training data", pts: tr.xs.map((x, i) => [x, tr.ys[i]] as [number, number]), dots: true, color: "var(--c-data)" },
            ]}
            yDomain={[-2, 2]}
            xLabel="x"
            yLabel="y"
            height={230}
          />
          <LineChart
            series={[
              { name: "train error", pts: sweep.map((s) => [s.d, s.tr]) },
              { name: "test error", pts: sweep.map((s) => [s.d, Math.min(s.te, 3)]) },
            ]}
            xLabel="polynomial degree (model complexity)"
            yLabel="MSE"
            vLines={[{ x: deg, label: "you" }]}
            height={170}
          />
        </div>
        <div className="controls">
          <Slider label="Polynomial degree" value={deg} min={0} max={15} step={1} onChange={setDeg} />
          <Slider label="Ridge penalty λ" value={lambda} min={0} max={1} step={0.001} onChange={setLambda} />
          <Slider label="Training points" value={nPts} min={5} max={200} step={1} onChange={setNPts} />
          <Slider label="Noise" value={noise} min={0} max={0.8} step={0.01} onChange={setNoise} />
          <Toggle label="Show refits on 8 other samples (variance)" value={ghosts} onChange={setGhosts} />
          <div className="stats">
            <Stat label="Train MSE" value={mse(c, tr).toFixed(3)} />
            <Stat label="Test MSE" value={mse(c, te).toFixed(3)} tone={mse(c, te) > 2 * mse(c, tr) + 0.05 ? "warn" : undefined} />
          </div>
          <p className="muted small">Low degree: both errors high (bias). High degree: train error near zero but test error explodes and refits disagree wildly (variance). More data or λ tames it.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- gradient boosting with stumps ---------------- */
export function BoostingLab() {
  const [m, setM] = useState(5);
  const [eta, setEta] = useState(0.3);
  const data = useMemo(() => {
    const r = rng(3);
    return range(60).map(() => {
      const x = r() * 2 - 1;
      return { x, y: Math.sin(3 * x) + 0.4 * x + gauss(r) * 0.15 };
    });
  }, []);
  const fitStump = (res: number[]) => {
    let best = { thr: 0, l: 0, r: 0, err: Infinity };
    const xs = [...data.map((d) => d.x)].sort((a, b) => a - b);
    for (let i = 1; i < xs.length; i++) {
      const thr = (xs[i - 1] + xs[i]) / 2;
      const L = res.filter((_, j) => data[j].x < thr),
        R = res.filter((_, j) => data[j].x >= thr);
      const l = mean(L),
        rr = mean(R);
      const err = L.reduce((s, v) => s + (v - l) ** 2, 0) + R.reduce((s, v) => s + (v - rr) ** 2, 0);
      if (err < best.err) best = { thr, l, r: rr, err };
    }
    return best;
  };
  const model = useMemo(() => {
    const base = mean(data.map((d) => d.y));
    const stumps: { thr: number; l: number; r: number }[] = [];
    let pred = data.map(() => base);
    const errs: [number, number][] = [[0, mean(data.map((d, i) => (d.y - pred[i]) ** 2))]];
    for (let t = 0; t < 60; t++) {
      const res = data.map((d, i) => d.y - pred[i]);
      const s = fitStump(res);
      stumps.push(s);
      pred = pred.map((p, i) => p + eta * (data[i].x < s.thr ? s.l : s.r));
      errs.push([t + 1, mean(data.map((d, i) => (d.y - pred[i]) ** 2))]);
    }
    return { base, stumps, errs };
  }, [data, eta]);
  const f = (x: number, upto: number) => model.base + model.stumps.slice(0, upto).reduce((s, st) => s + eta * (x < st.thr ? st.l : st.r), 0);
  const grid = linspace(-1, 1, 200);
  const next = model.stumps[m];
  return (
    <LabFrame title="Gradient boosting: each tree fixes the last one's mistakes">
      <div className="labgrid">
        <div>
          <LineChart
            series={[
              { name: "data", pts: data.map((d) => [d.x, d.y]), dots: true, color: "var(--c-data)" },
              { name: `ensemble of ${m} stumps`, pts: grid.map((x) => [x, f(x, m)]), color: "var(--c-model)" },
            ]}
            xLabel="x"
            yLabel="y"
            height={210}
          />
          <LineChart
            series={[
              { name: "residuals left to explain", pts: data.map((d) => [d.x, d.y - f(d.x, m)]), dots: true, color: "var(--c-loss)" },
              ...(next ? [{ name: "next stump's fix", pts: grid.map((x) => [x, x < next.thr ? next.l : next.r] as [number, number]), color: "#c9a227" }] : []),
            ]}
            xLabel="x"
            yLabel="residual"
            height={170}
          />
        </div>
        <div className="controls">
          <Slider label="Boosting rounds" value={m} min={0} max={60} step={1} onChange={setM} />
          <Slider label="Learning rate (shrinkage)" value={eta} min={0.05} max={1} step={0.05} onChange={setEta} />
          <LineChart series={[{ name: "train MSE", pts: model.errs }]} xLabel="round" yLabel="MSE" vLines={[{ x: m }]} height={150} />
          <p className="muted small">A stump is a one-split tree. Alone it is weak. Each new stump is fit to what the ensemble still gets wrong (the residuals). Smaller learning rates need more rounds but usually generalize better.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- SVM ---------------- */
export function SVMLab() {
  const [C, setC] = useState(1);
  const [extra, setExtra] = useState<P[]>([]);
  const [cls, setCls] = useState<"teal" | "orange">("orange");
  const [view, setView] = useState<"linear SVM" | "kernel trick">("linear SVM");
  const [lift, setLift] = useState(0);
  const data = useMemo(() => [...makeData("blobs", 60, 0.02, 4), ...extra], [extra]);
  const w = useMemo(() => {
    let w0 = 0,
      w1 = 0,
      b = 0;
    const lam = 1 / (C * data.length);
    for (let t = 1; t <= 3000; t++) {
      const eta = 1 / (lam * t + 50);
      let g0 = lam * w0,
        g1 = lam * w1,
        gb = 0;
      for (const p of data) {
        const y = p.c ? 1 : -1;
        if (y * (w0 * p.x + w1 * p.y + b) < 1) {
          g0 -= (y * p.x) / data.length;
          g1 -= (y * p.y) / data.length;
          gb -= y / data.length;
        }
      }
      w0 -= eta * g0;
      w1 -= eta * g1;
      b -= eta * gb;
    }
    return { w0, w1, b };
  }, [data, C]);
  const marg = (p: P) => (p.c ? 1 : -1) * (w.w0 * p.x + w.w1 * p.y + w.b);
  const sv = data.map((p, i) => (marg(p) <= 1.02 ? i : -1)).filter((i) => i >= 0);
  const width = 2 / Math.hypot(w.w0, w.w1);
  const line = (off: number) => (ctx: CanvasRenderingContext2D, toPx: (x: number, y: number) => [number, number]) => {
    const pts: [number, number][] = [];
    for (const x of [-DOM, DOM]) if (Math.abs(w.w1) > 1e-6) pts.push(toPx(x, (off - w.b - w.w0 * x) / w.w1));
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(...pts[0]);
    ctx.lineTo(...pts[1]);
    ctx.stroke();
  };
  // kernel trick data
  const r1 = useMemo(() => {
    const r = rng(2);
    return range(40).map((i) => {
      const inner = i % 2 === 0;
      const x = inner ? (r() - 0.5) * 0.8 : (r() < 0.5 ? -1 : 1) * (0.6 + r() * 0.4);
      return { x, c: inner ? 0 : 1 };
    });
  }, []);
  return (
    <LabFrame title="Support vector machines">
      <Seg value={view} options={["linear SVM", "kernel trick"] as const} onChange={setView} />
      {view === "linear SVM" ? (
        <div className="labgrid">
          <PlotCanvas
            points={data}
            highlight={sv}
            predict={(x, y) => sigmoid(3 * (w.w0 * x + w.w1 * y + w.b))}
            onClick={(x, y) => setExtra((e) => [...e, { x, y, c: cls === "orange" ? 1 : 0 }])}
            extra={(ctx, toPx) => {
              ctx.strokeStyle = "#000";
              ctx.lineWidth = 2;
              ctx.setLineDash([]);
              line(0)(ctx, toPx);
              ctx.setLineDash([6, 4]);
              ctx.lineWidth = 1.2;
              line(1)(ctx, toPx);
              line(-1)(ctx, toPx);
              ctx.setLineDash([]);
            }}
          />
          <div className="controls">
            <Slider label="C (how much to punish margin violations)" value={C} min={0.01} max={100} log onChange={setC} />
            <div className="row">
              <span className="muted">Click adds:</span>
              <Seg value={cls} options={["teal", "orange"] as const} onChange={setCls} />
              {extra.length > 0 && <button onClick={() => setExtra([])}>Clear added</button>}
            </div>
            <div className="stats">
              <Stat label="Margin width" value={width.toFixed(3)} />
              <Stat label="Support vectors" value={sv.length} />
            </div>
            <p className="muted small">Dashed lines are the margin. Outlined points are support vectors: only they decide the boundary. Add an orange point deep in teal territory, then compare small C (wide, tolerant margin) with large C (narrow, strict).</p>
          </div>
        </div>
      ) : (
        <div className="labgrid">
          <LineChart
            series={[0, 1].map((c) => ({
              name: c ? "outer class" : "inner class",
              dots: true,
              color: c ? "var(--c-model)" : "var(--c-data)",
              pts: r1.filter((p) => p.c === c).map((p) => [p.x, lift * p.x * p.x] as [number, number]),
            })).concat(lift > 0.5 ? [{ name: "separating line", dots: false, color: "#000", pts: [[-1, 0.18 * lift], [1, 0.18 * lift]] }] : [])}
            xLabel="x"
            yLabel={lift > 0 ? "x² (new feature)" : "(all on one line)"}
            yDomain={[-0.1, 1]}
            height={240}
          />
          <div className="controls">
            <Slider label="Lift into 2D: add feature x²" value={lift} min={0} max={1} step={0.01} onChange={setLift} />
            <p className="small">In 1D the inner class sits between two outer groups, so no single cut separates them. Add the feature x² and the data becomes separable by a straight line. A kernel does this kind of lifting implicitly, even into infinitely many dimensions (RBF kernel), without computing the new features.</p>
          </div>
        </div>
      )}
    </LabFrame>
  );
}

/* ---------------- anomaly detection ---------------- */
export function AnomalyLab() {
  const [method, setMethod] = useState<"z-score" | "kNN distance">("z-score");
  const [thr, setThr] = useState(3);
  const [extra, setExtra] = useState<P[]>([]);
  const data = useMemo(() => {
    const r = rng(5);
    const normal = range(200).map(() => ({ x: gauss(r) * 0.25 - 0.1, y: gauss(r) * 0.15 + 0.1, c: 0 }));
    const anom = [
      { x: 0.9, y: 0.9, c: 1 },
      { x: -0.95, y: -0.7, c: 1 },
      { x: 0.7, y: -0.8, c: 1 },
      { x: 0.1, y: 0.75, c: 1 },
      { x: 0.42, y: 0.42, c: 1 },
    ];
    return [...normal, ...anom, ...extra];
  }, [extra]);
  const mx = mean(data.map((p) => p.x)),
    my = mean(data.map((p) => p.y));
  const sx = std(data.map((p) => p.x)),
    sy = std(data.map((p) => p.y));
  const score = (x: number, y: number) => {
    if (method === "z-score") return Math.hypot((x - mx) / sx, (y - my) / sy);
    const d = data.map((p) => Math.hypot(p.x - x, p.y - y)).sort((a, b) => a - b);
    return (d[5] ?? 0) * 10;
  };
  const flagged = data.map((p, i) => (score(p.x, p.y) > thr ? i : -1)).filter((i) => i >= 0);
  const tp = flagged.filter((i) => data[i].c === 1).length;
  const totalAnom = data.filter((p) => p.c === 1).length;
  return (
    <LabFrame title="Anomaly detection">
      <div className="labgrid">
        <PlotCanvas points={data.map((p) => ({ ...p, c: 0 }))} highlight={flagged} predict={(x, y) => (score(x, y) > thr ? 0.85 : 0.3)} res={40} onClick={(x, y) => setExtra((e) => [...e, { x, y, c: 1 }])} />
        <div className="controls">
          <Seg value={method} options={["z-score", "kNN distance"] as const} onChange={setMethod} />
          <Slider label="Threshold" value={thr} min={0.5} max={6} step={0.1} onChange={setThr} />
          <div className="stats">
            <Stat label="Flagged" value={flagged.length} />
            <Stat label="Real anomalies caught" value={`${tp} / ${totalAnom}`} />
            <Stat label="False alarms" value={flagged.length - tp} tone={flagged.length - tp > 5 ? "warn" : undefined} />
          </div>
          <p className="muted small">Outlined points are flagged. Click to inject your own anomaly. z-score assumes one roughly round cluster; kNN distance works for any shape but is slower and needs a sensible k.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- time series ---------------- */
export function TimeSeriesLab() {
  const [trend, setTrend] = useState(0.05);
  const [amp, setAmp] = useState(3);
  const [period, setPeriod] = useState(12);
  const [noise, setNoise] = useState(1);
  const [win, setWin] = useState(6);
  const N = 120,
    H = 24;
  const series = useMemo(() => {
    const r = rng(8);
    return range(N + H).map((t) => 10 + trend * t + amp * Math.sin((2 * Math.PI * t) / period) + gauss(r) * noise);
  }, [trend, amp, period, noise]);
  const hist = series.slice(0, N),
    future = series.slice(N);
  const naive = range(H).map(() => hist[N - 1]);
  const snaive = range(H).map((h) => hist[N - period + (h % period)]);
  const ma = range(H).map(() => mean(hist.slice(N - win)));
  const tt = range(N);
  const mt = mean(tt),
    mh = mean(hist);
  const slope = tt.reduce((s, t) => s + (t - mt) * (hist[t] - mh), 0) / tt.reduce((s, t) => s + (t - mt) ** 2, 0);
  const detr = hist.map((v, t) => v - (mh + slope * (t - mt)));
  const seas = range(period).map((p) => mean(detr.filter((_, t) => t % period === p)));
  const combo = range(H).map((h) => mh + slope * (N + h - mt) + seas[(N + h) % period]);
  const mae = (f: number[]) => mean(f.map((v, i) => Math.abs(v - future[i])));
  const smooth = hist.map((_, t) => (t >= win - 1 ? mean(hist.slice(t - win + 1, t + 1)) : NaN));
  const methods = [
    { name: "naive (last value)", f: naive },
    { name: "seasonal naive", f: snaive },
    { name: `moving avg (${win})`, f: ma },
    { name: "trend + seasonality", f: combo },
  ];
  return (
    <LabFrame title="Time series: decompose and forecast">
      <LineChart
        series={[
          { name: "history", pts: hist.map((v, t) => [t, v]), color: "var(--c-data)" },
          { name: "moving average", pts: smooth.map((v, t) => [t, v] as [number, number]), color: "var(--muted)", width: 1.5 },
          { name: "actual future", pts: future.map((v, h) => [N + h, v]), color: "var(--fg)", dashed: true },
          ...methods.map((m, i) => ({ name: m.name, pts: m.f.map((v, h) => [N + h, v] as [number, number]), color: ["#c9a227", "var(--c-loss)", "var(--accent)", "var(--c-model)"][i] })),
        ]}
        xLabel="time step"
        yLabel="value"
        vLines={[{ x: N, label: "now" }]}
        height={260}
      />
      <div className="labgrid">
        <div className="controls">
          <Slider label="Trend per step" value={trend} min={-0.2} max={0.2} step={0.005} onChange={setTrend} />
          <Slider label="Seasonal amplitude" value={amp} min={0} max={8} step={0.1} onChange={setAmp} />
          <Slider label="Season length" value={period} min={4} max={30} step={1} onChange={setPeriod} />
          <Slider label="Noise" value={noise} min={0} max={4} step={0.1} onChange={setNoise} />
          <Slider label="Moving-average window" value={win} min={2} max={30} step={1} onChange={setWin} />
        </div>
        <div>
          <h5>Forecast error on the next {H} steps (MAE, lower is better)</h5>
          <Bars items={methods.map((m, i) => ({ label: m.name, value: mae(m.f), color: ["#c9a227", "var(--c-loss)", "var(--accent)", "var(--c-model)"][i] }))} />
          <p className="muted small">Never shuffle time series for validation: always train on the past and test on the future, as here.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- hyperparameter search ---------------- */
export function TuningLab() {
  const [budget, setBudget] = useState(16);
  const [method, setMethod] = useState<"grid" | "random" | "coarse-to-fine">("grid");
  const [seed, setSeed] = useState(1);
  const score = (a: number, b: number) => 0.92 * Math.exp(-((a - 0.68) ** 2) / 0.012 - ((b - 0.3) ** 2) / 0.25) + 0.05 * Math.sin(8 * b) + 0.03;
  const pts = useMemo(() => {
    const r = rng(seed);
    if (method === "grid") {
      const g = Math.max(1, Math.floor(Math.sqrt(budget)));
      return range(g * g).map((i) => [(i % g + 0.5) / g, (Math.floor(i / g) + 0.5) / g]);
    }
    if (method === "random") return range(budget).map(() => [r(), r()]);
    const half = Math.ceil(budget / 2);
    const first = range(half).map(() => [r(), r()]);
    const best = first.reduce((b, p) => (score(p[0], p[1]) > score(b[0], b[1]) ? p : b));
    return [...first, ...range(budget - half).map(() => [Math.min(1, Math.max(0, best[0] + (r() - 0.5) * 0.2)), Math.min(1, Math.max(0, best[1] + (r() - 0.5) * 0.2))])];
  }, [budget, method, seed]);
  const best = pts.reduce((b, p) => (score(p[0], p[1]) > score(b[0], b[1]) ? p : b), pts[0]);
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const S = 300,
      n = 60;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const s = score((i + 0.5) / n, 1 - (j + 0.5) / n);
        ctx.fillStyle = `rgba(47,111,237,${s})`;
        ctx.fillRect((i * S) / n, (j * S) / n, S / n + 1, S / n + 1);
      }
    pts.forEach((p) => {
      ctx.fillStyle = p === best ? "#e76f51" : "#fff";
      ctx.strokeStyle = "#000";
      ctx.beginPath();
      ctx.arc(p[0] * S, (1 - p[1]) * S, p === best ? 7 : 4, 0, 7);
      ctx.fill();
      ctx.stroke();
    });
  }, [pts, best]);
  return (
    <LabFrame title="Hyperparameter search">
      <div className="labgrid">
        <div>
          <canvas ref={ref} width={300} height={300} className="plotcanvas" aria-label="Validation score over two hyperparameters" />
          <p className="muted small">x: learning rate (important) · y: dropout (barely matters). Darker = better validation score.</p>
        </div>
        <div className="controls">
          <Seg value={method} options={["grid", "random", "coarse-to-fine"] as const} onChange={setMethod} />
          <Slider label="Budget (training runs)" value={budget} min={4} max={64} step={1} onChange={setBudget} />
          <button onClick={() => setSeed((s) => s + 1)}>Reroll random</button>
          <div className="stats">
            <Stat label="Runs used" value={pts.length} />
            <Stat label="Best score found" value={score(best[0], best[1]).toFixed(3)} />
            <Stat label="True best" value="0.95" />
          </div>
          <p className="muted small">A grid with 16 runs only tries 4 distinct learning rates. Random search tries 16, which matters when one hyperparameter is much more important than the other.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- permutation importance ---------------- */
export function ImportanceLab() {
  const [dup, setDup] = useState(true);
  const [shuffled, setShuffled] = useState<number | null>(null);
  const names = ["income", "debt_ratio", "age", "random_noise", "income_copy"];
  const data = useMemo(() => {
    const r = rng(12);
    return range(600).map(() => {
      const inc = gauss(r),
        debt = gauss(r),
        age = gauss(r),
        noise = gauss(r);
      const copy = inc + gauss(r) * 0.05;
      const z = 2 * inc - 1.2 * debt + 0.4 * age + gauss(r) * 0.6;
      return { x: [inc, debt, age, noise, copy], y: z > 0 ? 1 : 0 };
    });
  }, []);
  const used = dup ? [0, 1, 2, 3, 4] : [0, 1, 2, 3];
  const model = useMemo(() => {
    let w = new Array(5).fill(0),
      b = 0;
    for (let it = 0; it < 300; it++) {
      const g = new Array(5).fill(0);
      let gb = 0;
      for (const d of data) {
        const p = sigmoid(used.reduce((s, j) => s + w[j] * d.x[j], b));
        used.forEach((j) => (g[j] += (p - d.y) * d.x[j]));
        gb += p - d.y;
      }
      w = w.map((wi, j) => (used.includes(j) ? wi - (0.5 * g[j]) / data.length : 0));
      b -= (0.5 * gb) / data.length;
    }
    return { w, b };
  }, [dup]);
  const acc = (rows: { x: number[]; y: number }[]) => mean(rows.map((d) => ((sigmoid(used.reduce((s, j) => s + model.w[j] * d.x[j], model.b)) > 0.5 ? 1 : 0) === d.y ? 1 : 0)));
  const base = acc(data);
  const permuted = (j: number) => {
    const col = shuffle(data.map((d) => d.x[j]), rng(3 + j));
    return data.map((d, i) => ({ x: d.x.map((v, k) => (k === j ? col[i] : v)), y: d.y }));
  };
  const imps = used.map((j) => ({ label: names[j], value: Math.max(0, base - acc(permuted(j))) }));
  return (
    <LabFrame title="Which features matter? Permutation importance">
      <div className="labgrid">
        <div>
          <Bars items={imps} digits={3} highlight={shuffled ?? undefined} />
          <p className="muted small">Bar = accuracy lost when that column is shuffled (its link to the target destroyed).</p>
        </div>
        <div className="controls">
          <Toggle label='Include "income_copy" (a near-duplicate of income)' value={dup} onChange={setDup} />
          <div className="chips">
            {used.map((j, i) => (
              <button key={j} className={shuffled === i ? "on" : ""} onClick={() => setShuffled(shuffled === i ? null : i)}>
                shuffle {names[j]}
              </button>
            ))}
          </div>
          <div className="stats">
            <Stat label="Baseline accuracy" value={(base * 100).toFixed(1) + "%"} />
            {shuffled !== null && <Stat label={`After shuffling ${names[used[shuffled]]}`} value={(acc(permuted(used[shuffled])) * 100).toFixed(1) + "%"} />}
          </div>
          <p className="muted small">With the duplicate included, income looks less important, because the model can lean on the copy. Correlated features split importance between them. Importance describes the model, not the real world.</p>
          <p className="small">Learned weights: {used.map((j) => `${names[j]}=${fmt(model.w[j])}`).join(", ")}</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ---------------- train/test tree depth for decision tree lesson ---------------- */
export function TreeDepthLab() {
  const data = useMemo(() => makeData("moons", 300, 0.3, 2), []);
  const tr = data.slice(0, 200),
    te = data.slice(200);
  const pts = range(14).map((d) => {
    const t = buildTree(tr, d + 1, 1);
    const a = (s: P[]) => mean(s.map((p) => ((predictTree(t, p.x, p.y) >= 0.5 ? 1 : 0) === p.c ? 1 : 0)));
    return { d: d + 1, tr: a(tr), te: a(te) };
  });
  return (
    <LabFrame title="Tree depth vs accuracy">
      <LineChart series={[{ name: "train", pts: pts.map((p) => [p.d, p.tr]) }, { name: "test", pts: pts.map((p) => [p.d, p.te]) }]} xLabel="max depth" yLabel="accuracy" height={190} />
    </LabFrame>
  );
}
