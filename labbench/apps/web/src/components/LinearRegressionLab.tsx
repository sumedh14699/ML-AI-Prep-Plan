import { useMemo, useState } from "react";
import { XAxis, YAxis, CartesianGrid, Line, Scatter, ComposedChart, ResponsiveContainer } from "recharts";

// Seeded RNG so the lesson is reproducible.
function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
}
function gauss(r: () => number) {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
}

export function LinearRegressionLab() {
  const [slope, setSlope] = useState(0.5);
  const [intercept, setIntercept] = useState(0);
  const [noise, setNoise] = useState(1.5);
  const [outlier, setOutlier] = useState(false);

  const data = useMemo(() => {
    const r = rng(42);
    const pts = Array.from({ length: 30 }, (_, i) => {
      const x = (i / 29) * 10;
      return { x, y: 2 * x + 1 + gauss(r) * noise };
    });
    if (outlier) pts.push({ x: 9.5, y: -15 });
    return pts;
  }, [noise, outlier]);

  const n = data.length;
  const mx = data.reduce((a, p) => a + p.x, 0) / n;
  const my = data.reduce((a, p) => a + p.y, 0) / n;
  const bestSlope =
    data.reduce((a, p) => a + (p.x - mx) * (p.y - my), 0) / data.reduce((a, p) => a + (p.x - mx) ** 2, 0);
  const bestInt = my - bestSlope * mx;
  const mse = (m: number, b: number) => data.reduce((a, p) => a + (p.y - (m * p.x + b)) ** 2, 0) / n;
  const cur = mse(slope, intercept);
  const best = mse(bestSlope, bestInt);

  const merged = [
    ...data.map((d) => ({ x: d.x, y: d.y, fit: slope * d.x + intercept })),
  ].sort((a, b) => a.x - b.x);

  return (
    <figure className="block lab">
      <figcaption>
        <span className="tag">Playground</span> Fit the line by hand
      </figcaption>
      <div className="labgrid">
        <div style={{ height: 280 }}>
          <ResponsiveContainer>
            <ComposedChart data={merged} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="x" domain={[0, 10]} />
              <YAxis type="number" domain={[-20, 30]} allowDataOverflow />
              <Scatter dataKey="y" fill="var(--c-data)" isAnimationActive={false} />
              <Line dataKey="fit" stroke="var(--c-model)" dot={false} strokeWidth={3} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <div className="controls">
          <label>
            Slope m: <b>{slope.toFixed(2)}</b>
            <input type="range" min={-2} max={5} step={0.05} value={slope} onChange={(e) => setSlope(+e.target.value)} />
          </label>
          <label>
            Intercept b: <b>{intercept.toFixed(2)}</b>
            <input type="range" min={-10} max={10} step={0.1} value={intercept} onChange={(e) => setIntercept(+e.target.value)} />
          </label>
          <label>
            Noise: <b>{noise.toFixed(1)}</b>
            <input type="range" min={0} max={6} step={0.1} value={noise} onChange={(e) => setNoise(+e.target.value)} />
          </label>
          <label>
            <input type="checkbox" checked={outlier} onChange={(e) => setOutlier(e.target.checked)} /> Add one outlier
          </label>
          <div className="stat">
            Your error (MSE): <b>{cur.toFixed(2)}</b>
          </div>
          <div className="stat">
            Best possible: <b>{best.toFixed(2)}</b> at m={bestSlope.toFixed(2)}, b={bestInt.toFixed(2)}
          </div>
          <button
            onClick={() => {
              setSlope(+bestSlope.toFixed(2));
              setIntercept(+bestInt.toFixed(2));
            }}
          >
            Snap to best fit
          </button>
        </div>
      </div>
    </figure>
  );
}
