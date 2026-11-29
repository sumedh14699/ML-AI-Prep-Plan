import { useEffect, useMemo, useRef, useState } from "react";
import { makeData, split, accuracy, confusion, DATASETS, type DatasetName, type P, IRIS_CSV, housesCSV, parseCSV } from "../../lib/datasets";
import { LogReg, knn, buildTree, predictTree, buildForest, predictForest, feats, treeDepth, treeLeaves, type FeatSet, type TreeNode } from "../../lib/classic";
import { MLP, type Act } from "../../lib/nn";
import { rng, gauss, mean, std, fmt, linspace, shuffle } from "../../lib/rng";
import { PlotCanvas } from "../ui/PlotCanvas";
import { LineChart, Bars, Heatmap } from "../ui/Chart";
import { LabFrame, Slider, Select, Seg, Toggle, Stat, useLoop } from "../ui/Controls";
import { useProgress } from "../../store";

type ModelName = "logreg" | "knn" | "tree" | "forest" | "mlp";
const MODEL_LABELS: { value: ModelName; label: string }[] = [
  { value: "logreg", label: "Logistic regression" },
  { value: "knn", label: "k-nearest neighbours" },
  { value: "tree", label: "Decision tree" },
  { value: "forest", label: "Random forest" },
  { value: "mlp", label: "Neural network (MLP)" },
];

function TreeView({ t, depth = 0 }: { t: TreeNode; depth?: number }) {
  if (depth > 4) return <div className="tnode muted">…</div>;
  if (t.leaf)
    return (
      <div className="tnode leaf" style={{ borderColor: t.p >= 0.5 ? "var(--c-model)" : "var(--c-data)" }}>
        leaf: P(orange)={t.p.toFixed(2)} · n={t.n}
      </div>
    );
  return (
    <div className="tnode">
      <div>
        <b>{t.feat === 0 ? "x" : "y"} &lt; {t.thr.toFixed(2)}?</b> <small className="muted">n={t.n}, gini={t.gini.toFixed(2)}</small>
      </div>
      <div className="tkids">
        <div>
          <small>yes</small>
          <TreeView t={t.left} depth={depth + 1} />
        </div>
        <div>
          <small>no</small>
          <TreeView t={t.right} depth={depth + 1} />
        </div>
      </div>
    </div>
  );
}

/** The Model Trainer: pick data + model, tune, watch the decision boundary, log runs. */
export function ClassifierLab({
  dataset = "moons",
  model: model0 = "logreg",
  models,
  showTree = true,
}: {
  dataset?: DatasetName;
  model?: ModelName;
  models?: ModelName[];
  showTree?: boolean;
}) {
  const addRun = useProgress((s) => s.addRun);
  const [ds, setDs] = useState<DatasetName>(dataset);
  const [noise, setNoise] = useState(0.12);
  const [n, setN] = useState(200);
  const [testFrac, setTestFrac] = useState(0.3);
  const [extra, setExtra] = useState<P[]>([]);
  const [model, setModel] = useState<ModelName>(model0);
  const [f, setF] = useState<FeatSet>({});
  const [lr, setLr] = useState(0.1);
  const [l2, setL2] = useState(0);
  const [k, setK] = useState(5);
  const [depth, setDepth] = useState(4);
  const [nTrees, setNTrees] = useState(15);
  const [hidden, setHidden] = useState("8,8");
  const [act, setAct] = useState<Act>("tanh");
  const [click, setClick] = useState<"add teal" | "add orange" | "query">("add orange");
  const [query, setQuery] = useState<{ x: number; y: number; nb: number[]; p: number } | null>(null);
  const [running, setRunning] = useState(false);
  const [ver, setVer] = useState(0);
  const [losses, setLosses] = useState<[number, number][]>([]);
  const epoch = useRef(0);

  const data = useMemo(() => [...makeData(ds, n, noise, 3), ...extra], [ds, n, noise, extra]);
  const { train, test } = useMemo(() => split(data, testFrac, 11), [data, testFrac]);

  // iterative models
  const makeIter = () => {
    const sizes = hidden
      .split(",")
      .map((s) => parseInt(s.trim()))
      .filter((x) => x > 0)
      .slice(0, 6)
      .map((x) => Math.min(x, 32));
    return { lr: new LogReg(f), mlp: new MLP([feats(0, 0, f).length, ...sizes, 1], act, "sigmoid", 5) };
  };
  const iter = useRef<{ lr: LogReg; mlp: MLP } | null>(null);
  if (!iter.current) iter.current = makeIter();
  const resetIter = () => {
    iter.current = makeIter();
    epoch.current = 0;
    setLosses([]);
    setVer((v) => v + 1);
  };
  useEffect(resetIter, [model, f.sq, f.cross, f.sin, hidden, act, ds, n, noise, extra, testFrac]);

  const stepTrain = (steps: number) => {
    let loss = 0;
    const X = train.map((p) => feats(p.x, p.y, f));
    const Y = train.map((p) => p.c);
    for (let s = 0; s < steps; s++) {
      if (model === "logreg") loss = iter.current!.lr.step(train, lr * 5, l2);
      else loss = iter.current!.mlp.train(X, Y, lr * 0.3, "adam", l2);
      epoch.current++;
    }
    setLosses((L) => [...L, [epoch.current, loss] as [number, number]].slice(-400));
    setVer((v) => v + 1);
  };
  useLoop(running && (model === "logreg" || model === "mlp"), () => stepTrain(model === "mlp" ? 4 : 10), 20);

  const predict = useMemo(() => {
    if (model === "knn") return (x: number, y: number) => knn(train, x, y, k).p;
    if (model === "tree") {
      const t = buildTree(train, depth, 2);
      const fn = (x: number, y: number) => predictTree(t, x, y);
      (fn as any).tree = t;
      return fn;
    }
    if (model === "forest") {
      const fr = buildForest(train, nTrees, depth, 9);
      return (x: number, y: number) => predictForest(fr, x, y);
    }
    if (model === "logreg") {
      const m = iter.current!.lr;
      return (x: number, y: number) => m.prob(x, y);
    }
    const m = iter.current!.mlp;
    return (x: number, y: number) => m.predict(feats(x, y, f));
  }, [model, train, k, depth, nTrees, ver]);

  const trainAcc = accuracy(train, predict);
  const testAcc = accuracy(test, predict);
  const cm = confusion(test, predict);
  const iterative = model === "logreg" || model === "mlp";
  const tree: TreeNode | undefined = (predict as any).tree;

  const cfg = (): Record<string, string | number | boolean> => {
    const base: Record<string, string | number | boolean> = { dataset: ds, noise, n, model };
    if (model === "logreg") Object.assign(base, { lr, l2, x2: !!f.sq, xy: !!f.cross, sin: !!f.sin, epochs: epoch.current });
    if (model === "mlp") Object.assign(base, { lr, l2, hidden, act, epochs: epoch.current });
    if (model === "knn") base.k = k;
    if (model === "tree") base.depth = depth;
    if (model === "forest") Object.assign(base, { depth, nTrees });
    return base;
  };

  return (
    <LabFrame
      title="Model trainer"
      actions={
        <button onClick={() => addRun({ lab: "Model trainer", config: cfg(), metrics: { train_acc: trainAcc, test_acc: testAcc } })} title="Save this configuration and score to the Experiments page">
          ＋ Log run
        </button>
      }
    >
      <div className="labgrid">
        <div>
          <PlotCanvas
            points={train}
            testPoints={test}
            predict={predict}
            highlight={query?.nb ?? []}
            onClick={(x, y) => {
              if (click === "query") {
                const r = knn(train, x, y, k);
                setQuery({ x, y, nb: r.neighbors, p: predict(x, y) });
              } else setExtra((e) => [...e, { x, y, c: click === "add orange" ? 1 : 0 }]);
            }}
            extra={
              query
                ? (ctx, toPx) => {
                    const [qx, qy] = toPx(query.x, query.y);
                    if (model === "knn")
                      for (const i of query.nb) {
                        const [px, py] = toPx(train[i].x, train[i].y);
                        ctx.strokeStyle = "rgba(0,0,0,.5)";
                        ctx.beginPath();
                        ctx.moveTo(qx, qy);
                        ctx.lineTo(px, py);
                        ctx.stroke();
                      }
                    ctx.fillStyle = "#000";
                    ctx.fillRect(qx - 5, qy - 5, 10, 10);
                  }
                : undefined
            }
          />
          <p className="muted small">Filled dots: training data. White dots: held-out test data. Background: model's belief (teal ↔ orange).</p>
          <div className="row">
            <span className="muted">Click canvas to:</span>
            <Seg value={click} options={["add teal", "add orange", "query"] as const} onChange={setClick} />
            {extra.length > 0 && <button onClick={() => setExtra([])}>Remove {extra.length} added</button>}
          </div>
          {query && (
            <p className="small">
              Query point → P(orange) = <b>{query.p.toFixed(2)}</b>
              {model === "knn" && ` (from ${k} highlighted neighbours)`}
            </p>
          )}
        </div>
        <div className="controls">
          <Select label="Dataset" value={ds} options={DATASETS} onChange={setDs} />
          <Slider label="Noise" value={noise} min={0} max={0.5} step={0.01} onChange={setNoise} />
          <Slider label="Samples" value={n} min={20} max={400} step={10} onChange={setN} />
          <Slider label="Test fraction" value={testFrac} min={0.1} max={0.6} step={0.05} onChange={setTestFrac} />
          <Select label="Model" value={model} options={models ? MODEL_LABELS.filter((m) => models.includes(m.value)) : MODEL_LABELS} onChange={setModel} />
          {(model === "logreg" || model === "mlp") && (
            <>
              <div className="chips">
                <span className="muted">Extra features:</span>
                <Toggle label="x², y²" value={!!f.sq} onChange={(b) => setF({ ...f, sq: b })} />
                <Toggle label="x·y" value={!!f.cross} onChange={(b) => setF({ ...f, cross: b })} />
                <Toggle label="sin" value={!!f.sin} onChange={(b) => setF({ ...f, sin: b })} />
              </div>
              <Slider label="Learning rate" value={lr} min={0.001} max={1} log onChange={setLr} />
              <Slider label="L2 regularization" value={l2} min={0} max={0.1} step={0.001} onChange={setL2} />
            </>
          )}
          {model === "mlp" && (
            <>
              <label className="select">
                <span>Hidden layers (comma list)</span>
                <input value={hidden} onChange={(e) => setHidden(e.target.value)} />
              </label>
              <Select label="Activation" value={act} options={["tanh", "relu", "sigmoid"] as Act[]} onChange={setAct} />
            </>
          )}
          {model === "knn" && <Slider label="k (neighbours)" value={k} min={1} max={51} step={2} onChange={setK} />}
          {(model === "tree" || model === "forest") && <Slider label="Max depth" value={depth} min={1} max={12} step={1} onChange={setDepth} />}
          {model === "forest" && <Slider label="Trees" value={nTrees} min={1} max={60} step={1} onChange={setNTrees} />}
          {iterative && (
            <div className="row">
              <button className="primary" onClick={() => setRunning(!running)}>
                {running ? "⏸ Pause" : "▶ Train"}
              </button>
              <button onClick={() => stepTrain(1)}>Step</button>
              <button onClick={() => { setRunning(false); resetIter(); }}>Reset weights</button>
              <span className="muted">epoch {epoch.current}</span>
            </div>
          )}
          <div className="stats">
            <Stat label="Train accuracy" value={(trainAcc * 100).toFixed(1) + "%"} />
            <Stat label="Test accuracy" value={(testAcc * 100).toFixed(1) + "%"} tone={trainAcc - testAcc > 0.1 ? "warn" : undefined} />
          </div>
          {trainAcc - testAcc > 0.1 && <p className="warnline">Train is much better than test: the model is memorizing (overfitting).</p>}
          <table className="mini cm">
            <caption>Test confusion matrix</caption>
            <tbody>
              <tr>
                <td />
                <th>pred teal</th>
                <th>pred orange</th>
              </tr>
              <tr>
                <th>is teal</th>
                <td className="ok">{cm.tn}</td>
                <td className="bad">{cm.fp}</td>
              </tr>
              <tr>
                <th>is orange</th>
                <td className="bad">{cm.fn}</td>
                <td className="ok">{cm.tp}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      {iterative && losses.length > 1 && <LineChart series={[{ name: "training loss", pts: losses }]} xLabel="epoch" yLabel="loss" height={150} />}
      {model === "tree" && showTree && tree && (
        <details className="treewrap" open>
          <summary>
            The learned tree (depth {treeDepth(tree)}, {treeLeaves(tree)} leaves)
          </summary>
          <TreeView t={tree} />
        </details>
      )}
    </LabFrame>
  );
}

/* ------------------------------------------------------------------ */

/** Data playground: inspect, profile, plot and split a table. Catches common data problems. */
export function DataLab({ initial = "houses" }: { initial?: "iris" | "houses" }) {
  const [src, setSrc] = useState<"iris" | "houses" | "upload">(initial);
  const [uploaded, setUploaded] = useState("");
  const text = src === "iris" ? IRIS_CSV : src === "houses" ? housesCSV() : uploaded || "a,b\n1,2";
  const { cols, rows } = useMemo(() => parseCSV(text), [text]);
  const numeric = cols.filter((_, j) => rows.every((r) => r[j] === null || typeof r[j] === "number"));
  const [col, setCol] = useState(numeric[1] ?? cols[0]);
  const [xc, setXc] = useState(numeric[1] ?? cols[0]);
  const [yc, setYc] = useState(numeric[numeric.length - 2] ?? cols[1]);
  const [target, setTarget] = useState(cols[cols.length - 1]);
  const [bins, setBins] = useState(12);
  const [testFrac, setTestFrac] = useState(0.2);
  const [tab, setTab] = useState<"table" | "profile" | "plots" | "split">("table");
  const ci = (c: string) => Math.max(0, cols.indexOf(c));
  const colVals = (c: string) => rows.map((r) => r[ci(c)]).filter((v): v is number => typeof v === "number");

  const profile = cols.map((c, j) => {
    const vals = rows.map((r) => r[j]);
    const missing = vals.filter((v) => v === null).length;
    const nums = vals.filter((v): v is number => typeof v === "number");
    const isNum = numeric.includes(c);
    const m = mean(nums),
      s = std(nums);
    const outliers = isNum ? nums.filter((v) => Math.abs(v - m) > 3 * s).length : 0;
    const unique = new Set(vals.map(String)).size;
    return { c, isNum, missing, m, s, min: Math.min(...nums), max: Math.max(...nums), outliers, unique };
  });
  const corr = (a: string, b: string) => {
    const pairs = rows.map((r) => [r[ci(a)], r[ci(b)]]).filter((p): p is [number, number] => typeof p[0] === "number" && typeof p[1] === "number");
    const ma = mean(pairs.map((p) => p[0])),
      mb = mean(pairs.map((p) => p[1]));
    const sa = std(pairs.map((p) => p[0])),
      sb = std(pairs.map((p) => p[1]));
    return mean(pairs.map((p) => (p[0] - ma) * (p[1] - mb))) / (sa * sb || 1);
  };
  const warnings: string[] = [];
  profile.forEach((p) => {
    if (p.missing) warnings.push(`"${p.c}" has ${p.missing} missing values. Decide: drop rows, fill (impute), or add an "is missing" flag.`);
    if (p.outliers) warnings.push(`"${p.c}" has ${p.outliers} value(s) more than 3 standard deviations from the mean. Check for data-entry errors.`);
    if (p.unique === rows.length && p.isNum && /id/i.test(p.c)) warnings.push(`"${p.c}" is unique per row (an ID). Never use it as a feature.`);
  });
  if (numeric.includes(target))
    numeric
      .filter((c) => c !== target)
      .forEach((c) => {
        if (Math.abs(corr(c, target)) > 0.9 && /per|price|sale/i.test(c)) warnings.push(`"${c}" is derived from the target "${target}" (r=${corr(c, target).toFixed(2)}). That is target leakage: it would not be known at prediction time.`);
      });

  const hv = colVals(col);
  const lo = Math.min(...hv),
    hi = Math.max(...hv);
  const hist = Array.from({ length: bins }, (_, i) => ({
    label: fmt(lo + ((hi - lo) * i) / bins, 1),
    value: hv.filter((v) => (v - lo) / (hi - lo || 1) >= i / bins && ((v - lo) / (hi - lo || 1) < (i + 1) / bins || (i === bins - 1 && v === hi))).length,
  }));
  const catCol = cols.find((c) => !numeric.includes(c));
  const cats = catCol ? [...new Set(rows.map((r) => String(r[ci(catCol)])))] : [];
  const scatterSeries = (catCol ? cats : ["all"]).map((cat) => ({
    name: cat,
    dots: true,
    pts: rows
      .filter((r) => !catCol || String(r[ci(catCol)]) === cat)
      .map((r) => [r[ci(xc)], r[ci(yc)]])
      .filter((p): p is [number, number] => typeof p[0] === "number" && typeof p[1] === "number"),
  }));

  const order = useMemo(() => shuffle(rows.map((_, i) => i), rng(5)), [rows]);
  const nTest = Math.round(rows.length * testFrac);
  const testIdx = new Set(order.slice(0, nTest));
  const balance = (idx: number[]) => {
    if (numeric.includes(target)) return mean(idx.map((i) => rows[i][ci(target)] as number).filter((v) => v !== null));
    const counts: Record<string, number> = {};
    idx.forEach((i) => (counts[String(rows[i][ci(target)])] = (counts[String(rows[i][ci(target)])] ?? 0) + 1));
    return counts;
  };
  const trainIdx = rows.map((_, i) => i).filter((i) => !testIdx.has(i));

  return (
    <LabFrame title="Data playground">
      <div className="row">
        <Seg value={src} options={["houses", "iris", "upload"] as const} onChange={setSrc} />
        {src === "upload" && (
          <input
            type="file"
            accept=".csv,text/csv"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (file) setUploaded(await file.text());
            }}
          />
        )}
        <span className="muted">
          {rows.length} rows × {cols.length} columns
        </span>
      </div>
      <div className="row">
        <Seg value={tab} options={["table", "profile", "plots", "split"] as const} onChange={setTab} />
      </div>
      {warnings.length > 0 && (
        <ul className="warnlist">
          {warnings.map((w) => (
            <li key={w}>⚠ {w}</li>
          ))}
        </ul>
      )}
      {tab === "table" && (
        <div className="tablewrap">
          <table className="compare">
            <thead>
              <tr>
                {cols.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, 20).map((r, i) => (
                <tr key={i}>
                  {r.map((v, j) => (
                    <td key={j} className={v === null ? "missing" : ""}>
                      {v === null ? "missing" : String(v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">First 20 rows. Missing cells are highlighted.</p>
        </div>
      )}
      {tab === "profile" && (
        <>
          <div className="tablewrap">
            <table className="compare">
              <thead>
                <tr>
                  <th>column</th>
                  <th>type</th>
                  <th>missing</th>
                  <th>unique</th>
                  <th>mean</th>
                  <th>std</th>
                  <th>min</th>
                  <th>max</th>
                  <th>outliers</th>
                </tr>
              </thead>
              <tbody>
                {profile.map((p) => (
                  <tr key={p.c}>
                    <td>{p.c}</td>
                    <td>{p.isNum ? "number" : "category"}</td>
                    <td className={p.missing ? "missing" : ""}>{p.missing}</td>
                    <td>{p.unique}</td>
                    <td>{p.isNum ? fmt(p.m) : "–"}</td>
                    <td>{p.isNum ? fmt(p.s) : "–"}</td>
                    <td>{p.isNum ? fmt(p.min) : "–"}</td>
                    <td>{p.isNum ? fmt(p.max) : "–"}</td>
                    <td className={p.outliers ? "missing" : ""}>{p.outliers}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h5>Correlation between numeric columns</h5>
          <Heatmap data={numeric.map((a) => numeric.map((b) => corr(a, b)))} rowLabels={numeric} colLabels={numeric.map((c) => c.slice(0, 8))} diverging />
        </>
      )}
      {tab === "plots" && (
        <div className="labgrid">
          <div>
            <Select label="Histogram of" value={col} options={numeric} onChange={setCol} />
            <Slider label="Bins" value={bins} min={3} max={30} step={1} onChange={setBins} />
            <Bars items={hist} digits={0} />
          </div>
          <div>
            <div className="row">
              <Select label="x" value={xc} options={numeric} onChange={setXc} />
              <Select label="y" value={yc} options={numeric} onChange={setYc} />
            </div>
            <LineChart series={scatterSeries} xLabel={xc} yLabel={yc} height={240} />
            <p className="muted small">
              Correlation r = {corr(xc, yc).toFixed(2)}
              {catCol ? `, coloured by ${catCol}` : ""}
            </p>
          </div>
        </div>
      )}
      {tab === "split" && (
        <div className="labgrid">
          <div className="controls">
            <Select label="Target column (what to predict)" value={target} options={cols} onChange={setTarget} />
            <Slider label="Test fraction" value={testFrac} min={0.05} max={0.5} step={0.05} onChange={setTestFrac} />
            <div className="stats">
              <Stat label="Train rows" value={rows.length - nTest} />
              <Stat label="Test rows" value={nTest} />
            </div>
            <p className="small">
              {numeric.includes(target) ? (
                <>
                  Mean target: train {fmt(balance(trainIdx) as number)}, test {fmt(balance([...testIdx]) as number)}
                </>
              ) : (
                <>
                  Class counts: train {JSON.stringify(balance(trainIdx))}, test {JSON.stringify(balance([...testIdx]))}
                </>
              )}
            </p>
          </div>
          <div className="splitviz">
            {rows.map((_, i) => (
              <span key={i} className={testIdx.has(i) ? "t" : ""} title={`row ${i + 1}: ${testIdx.has(i) ? "test" : "train"}`} />
            ))}
            <p className="muted small">Each square is a row. Dark squares go to the test set, chosen at random with a fixed seed.</p>
          </div>
        </div>
      )}
    </LabFrame>
  );
}

/* ------------------------------------------------------------------ */

/** Threshold, confusion matrix, precision/recall, ROC and PR curves. */
export function ThresholdLab() {
  const [sep, setSep] = useState(1.5);
  const [prev, setPrev] = useState(0.3);
  const [thr, setThr] = useState(0);
  const scores = useMemo(() => {
    const r = rng(4);
    const N = 1000;
    return Array.from({ length: N }, (_, i) => {
      const pos = i < N * prev;
      return { s: (pos ? sep / 2 : -sep / 2) + gauss(r), y: pos ? 1 : 0 };
    });
  }, [sep, prev]);
  const stats = (t: number) => {
    let tp = 0,
      fp = 0,
      tn = 0,
      fn = 0;
    for (const p of scores) {
      const yhat = p.s >= t;
      if (yhat && p.y) tp++;
      else if (yhat) fp++;
      else if (p.y) fn++;
      else tn++;
    }
    const prec = tp / (tp + fp || 1),
      rec = tp / (tp + fn || 1),
      fpr = fp / (fp + tn || 1);
    return { tp, fp, tn, fn, prec, rec, fpr, f1: (2 * prec * rec) / (prec + rec || 1), acc: (tp + tn) / scores.length };
  };
  const cur = stats(thr);
  const ts = linspace(-5, 5, 101);
  const curve = ts.map(stats);
  const roc: [number, number][] = curve.map((c) => [c.fpr, c.rec]);
  roc.sort((a, b) => a[0] - b[0]);
  const auc = roc.reduce((s, p, i) => (i ? s + (p[0] - roc[i - 1][0]) * (p[1] + roc[i - 1][1]) / 2 : 0), 0);
  const dens = (pos: boolean) =>
    linspace(-5, 5, 80).map((x) => {
      const m = pos ? sep / 2 : -sep / 2;
      return [x, (Math.exp(-((x - m) ** 2) / 2) / Math.sqrt(2 * Math.PI)) * (pos ? prev : 1 - prev)] as [number, number];
    });
  return (
    <LabFrame title="Threshold explorer">
      <div className="labgrid">
        <div>
          <LineChart series={[{ name: "negatives", pts: dens(false), color: "var(--c-data)" }, { name: "positives", pts: dens(true), color: "var(--c-model)" }]} xLabel="model score" yLabel="density" vLines={[{ x: thr, label: "threshold" }]} height={170} />
          <div className="row2">
            <LineChart series={[{ name: "ROC", pts: roc }, { name: "chance", pts: [[0, 0], [1, 1]], dashed: true, color: "var(--muted)" }, { name: "you", pts: [[cur.fpr, cur.rec]], dots: true, color: "#000" }]} xLabel="false positive rate" yLabel="recall (TPR)" xDomain={[0, 1]} yDomain={[0, 1]} height={190} />
            <LineChart series={[{ name: "PR", pts: curve.filter((c) => c.tp + c.fp > 0).map((c) => [c.rec, c.prec] as [number, number]) }, { name: "you", pts: [[cur.rec, cur.prec]], dots: true, color: "#000" }]} xLabel="recall" yLabel="precision" xDomain={[0, 1]} yDomain={[0, 1]} height={190} />
          </div>
        </div>
        <div className="controls">
          <Slider label="Threshold" value={thr} min={-4} max={4} step={0.05} onChange={setThr} />
          <Slider label="Class separation (model quality)" value={sep} min={0} max={5} step={0.1} onChange={setSep} />
          <Slider label="Share of positives (prevalence)" value={prev} min={0.01} max={0.5} step={0.01} onChange={setPrev} />
          <table className="mini cm">
            <tbody>
              <tr>
                <td />
                <th>pred −</th>
                <th>pred +</th>
              </tr>
              <tr>
                <th>actual −</th>
                <td className="ok">TN {cur.tn}</td>
                <td className="bad">FP {cur.fp}</td>
              </tr>
              <tr>
                <th>actual +</th>
                <td className="bad">FN {cur.fn}</td>
                <td className="ok">TP {cur.tp}</td>
              </tr>
            </tbody>
          </table>
          <div className="stats">
            <Stat label="Accuracy" value={(cur.acc * 100).toFixed(1) + "%"} />
            <Stat label="Precision" value={(cur.prec * 100).toFixed(1) + "%"} />
            <Stat label="Recall" value={(cur.rec * 100).toFixed(1) + "%"} />
            <Stat label="F1" value={cur.f1.toFixed(3)} />
            <Stat label="ROC AUC" value={auc.toFixed(3)} />
          </div>
          <p className="muted small">Try prevalence 0.02: accuracy stays high even when recall is terrible. That is why accuracy misleads on imbalanced data.</p>
        </div>
      </div>
    </LabFrame>
  );
}

/* ------------------------------------------------------------------ */

/** k-fold cross-validation, plus a duplicate-rows leakage experiment with real scores. */
export function KFoldViz() {
  const [k, setK] = useState(5);
  const [fold, setFold] = useState(0);
  const [dupes, setDupes] = useState(false);
  const [grouped, setGrouped] = useState(false);
  const base = useMemo(() => makeData("moons", 120, 0.35, 8).map((p, i) => ({ ...p, g: i })), []);
  const data = useMemo(() => {
    if (!dupes) return base;
    const r = rng(2);
    return [...base, ...base.map((p) => ({ ...p, x: p.x + gauss(r) * 0.01, y: p.y + gauss(r) * 0.01 }))];
  }, [dupes, base]);
  const order = useMemo(() => {
    if (grouped) {
      const groups = shuffle([...new Set(data.map((d) => d.g))], rng(3));
      const gf = new Map(groups.map((g, i) => [g, i % k]));
      return data.map((d) => gf.get(d.g)!);
    }
    const idx = shuffle(data.map((_, i) => i), rng(3));
    const f = new Array(data.length);
    idx.forEach((ix, j) => (f[ix] = j % k));
    return f as number[];
  }, [data, k, grouped]);
  const scores = useMemo(
    () =>
      Array.from({ length: k }, (_, fi) => {
        const tr = data.filter((_, i) => order[i] !== fi);
        const te = data.filter((_, i) => order[i] === fi);
        return accuracy(te, (x, y) => knn(tr, x, y, 1).p);
      }),
    [data, order, k],
  );
  const fd = Math.min(fold, k - 1);
  return (
    <LabFrame title="Cross-validation and leakage">
      <div className="controls">
        <Slider label="Folds (k)" value={k} min={2} max={10} step={1} onChange={(v) => { setK(v); setFold(0); }} />
        <Toggle label="Dataset contains near-duplicate rows (e.g. the same patient twice)" value={dupes} onChange={setDupes} />
        <Toggle label="Group-aware split (keep duplicates in the same fold)" value={grouped} onChange={setGrouped} />
      </div>
      <div className="folds">
        {Array.from({ length: k }, (_, fi) => (
          <button key={fi} className={"foldrow " + (fi === fd ? "on" : "")} onClick={() => setFold(fi)}>
            <span className="muted">fold {fi + 1}</span>
            <span className="foldcells">
              {Array.from({ length: k }, (_, j) => (
                <i key={j} className={j === fi ? "val" : "tr"} />
              ))}
            </span>
            <span>val acc {(scores[fi] * 100).toFixed(1)}%</span>
          </button>
        ))}
      </div>
      <div className="stats">
        <Stat label="Mean CV accuracy (1-NN)" value={(mean(scores) * 100).toFixed(1) + "%"} tone={dupes && !grouped ? "warn" : undefined} />
        <Stat label="Spread (std)" value={(std(scores) * 100).toFixed(1) + "%"} />
      </div>
      {dupes && !grouped && <p className="warnline">The score jumped because each validation row has a twin in the training folds. The model is being tested on data it has already seen. Turn on the group-aware split.</p>}
    </LabFrame>
  );
}
