import { rng, gauss, shuffle } from "./rng";

export interface P {
  x: number;
  y: number;
  c: number;
}
export type DatasetName = "blobs" | "linear" | "xor" | "circles" | "moons" | "spiral";
export const DATASETS: DatasetName[] = ["blobs", "linear", "xor", "circles", "moons", "spiral"];

/** 2D binary classification datasets in roughly [-1, 1]². */
export function makeData(name: DatasetName, n = 200, noise = 0.1, seed = 1): P[] {
  const r = rng(seed);
  const pts: P[] = [];
  for (let i = 0; i < n; i++) {
    let c = i % 2;
    let x = 0,
      y = 0;
    switch (name) {
      case "blobs":
        x = (c ? 0.45 : -0.45) + gauss(r) * 0.22;
        y = (c ? 0.45 : -0.45) + gauss(r) * 0.22;
        break;
      case "linear":
        x = r() * 2 - 1;
        y = r() * 2 - 1;
        c = y > 0.5 * x + 0.1 ? 1 : 0;
        break;
      case "xor":
        x = (r() * 0.9 + 0.08) * (r() < 0.5 ? -1 : 1);
        y = (r() * 0.9 + 0.08) * (r() < 0.5 ? -1 : 1);
        c = x * y > 0 ? 1 : 0;
        break;
      case "circles": {
        const rad = c ? r() * 0.38 : 0.62 + r() * 0.3;
        const a = r() * Math.PI * 2;
        x = rad * Math.cos(a);
        y = rad * Math.sin(a);
        break;
      }
      case "moons": {
        const a = r() * Math.PI;
        if (c) {
          x = Math.cos(a) - 0.5;
          y = Math.sin(a) - 0.25;
        } else {
          x = 0.5 - Math.cos(a);
          y = 0.25 - Math.sin(a);
        }
        x *= 0.8;
        y *= 0.8;
        break;
      }
      case "spiral": {
        const t = (Math.floor(i / 2) / (n / 2)) * 1;
        const rad = 0.08 + t * 0.9;
        const a = t * 3.5 * Math.PI + c * Math.PI;
        x = rad * Math.cos(a);
        y = rad * Math.sin(a);
        break;
      }
    }
    pts.push({ x: x + gauss(r) * noise, y: y + gauss(r) * noise, c });
  }
  return pts;
}

export function split<T>(pts: T[], testFrac = 0.3, seed = 7): { train: T[]; test: T[] } {
  const s = shuffle(pts, rng(seed));
  const k = Math.round(s.length * (1 - testFrac));
  return { train: s.slice(0, k), test: s.slice(k) };
}

export function accuracy(pts: P[], predict: (x: number, y: number) => number) {
  if (!pts.length) return 0;
  return pts.filter((p) => (predict(p.x, p.y) >= 0.5 ? 1 : 0) === p.c).length / pts.length;
}

export function confusion(pts: P[], predict: (x: number, y: number) => number) {
  const m = { tp: 0, fp: 0, tn: 0, fn: 0 };
  for (const p of pts) {
    const yhat = predict(p.x, p.y) >= 0.5 ? 1 : 0;
    if (yhat && p.c) m.tp++;
    else if (yhat && !p.c) m.fp++;
    else if (!yhat && !p.c) m.tn++;
    else m.fn++;
  }
  return m;
}

/** Small real dataset: Fisher's iris (sepal length, sepal width, petal length, petal width, species). */
export const IRIS_CSV = `sepal_length,sepal_width,petal_length,petal_width,species
5.1,3.5,1.4,0.2,setosa
4.9,3.0,1.4,0.2,setosa
4.7,3.2,1.3,0.2,setosa
4.6,3.1,1.5,0.2,setosa
5.0,3.6,1.4,0.2,setosa
5.4,3.9,1.7,0.4,setosa
4.6,3.4,1.4,0.3,setosa
5.0,3.4,1.5,0.2,setosa
4.4,2.9,1.4,0.2,setosa
4.9,3.1,1.5,0.1,setosa
5.4,3.7,1.5,0.2,setosa
4.8,3.4,1.6,0.2,setosa
4.8,3.0,1.4,0.1,setosa
4.3,3.0,1.1,0.1,setosa
5.8,4.0,1.2,0.2,setosa
5.7,4.4,1.5,0.4,setosa
5.4,3.9,1.3,0.4,setosa
5.1,3.5,1.4,0.3,setosa
5.7,3.8,1.7,0.3,setosa
5.1,3.8,1.5,0.3,setosa
7.0,3.2,4.7,1.4,versicolor
6.4,3.2,4.5,1.5,versicolor
6.9,3.1,4.9,1.5,versicolor
5.5,2.3,4.0,1.3,versicolor
6.5,2.8,4.6,1.5,versicolor
5.7,2.8,4.5,1.3,versicolor
6.3,3.3,4.7,1.6,versicolor
4.9,2.4,3.3,1.0,versicolor
6.6,2.9,4.6,1.3,versicolor
5.2,2.7,3.9,1.4,versicolor
5.0,2.0,3.5,1.0,versicolor
5.9,3.0,4.2,1.5,versicolor
6.0,2.2,4.0,1.0,versicolor
6.1,2.9,4.7,1.4,versicolor
5.6,2.9,3.6,1.3,versicolor
6.7,3.1,4.4,1.4,versicolor
5.6,3.0,4.5,1.5,versicolor
5.8,2.7,4.1,1.0,versicolor
6.2,2.2,4.5,1.5,versicolor
5.6,2.5,3.9,1.1,versicolor
6.3,3.3,6.0,2.5,virginica
5.8,2.7,5.1,1.9,virginica
7.1,3.0,5.9,2.1,virginica
6.3,2.9,5.6,1.8,virginica
6.5,3.0,5.8,2.2,virginica
7.6,3.0,6.6,2.1,virginica
4.9,2.5,4.5,1.7,virginica
7.3,2.9,6.3,1.8,virginica
6.7,2.5,5.8,1.8,virginica
7.2,3.6,6.1,2.5,virginica
6.5,3.2,5.1,2.0,virginica
6.4,2.7,5.3,1.9,virginica
6.8,3.0,5.5,2.1,virginica
5.7,2.5,5.0,2.0,virginica
5.8,2.8,5.1,2.4,virginica
6.4,3.2,5.3,2.3,virginica
6.5,3.0,5.5,1.8,virginica
7.7,3.8,6.7,2.2,virginica
7.7,2.6,6.9,2.3,virginica
6.0,2.2,5.0,1.5,virginica`;

/** Synthetic house prices with a few deliberate data problems (missing values, an outlier, a leaky column). */
export function housesCSV(n = 80, seed = 3) {
  const r = rng(seed);
  const rows = ["id,area_m2,bedrooms,age_years,distance_km,sale_price_k,price_per_m2"];
  for (let i = 1; i <= n; i++) {
    const area = Math.round(40 + r() * 160);
    const bed = Math.max(1, Math.round(area / 40 + gauss(r) * 0.7));
    const age = Math.round(r() * 60);
    const dist = +(1 + r() * 25).toFixed(1);
    let price = Math.round(area * 2.1 - age * 0.8 - dist * 3 + 60 + gauss(r) * 25);
    if (i === 17) price = 2400; // outlier / data-entry error
    const ageS = i % 13 === 0 ? "" : String(age); // missing values
    rows.push(`${i},${area},${bed},${ageS},${dist},${price},${(price / area).toFixed(2)}`);
  }
  return rows.join("\n");
}

export function parseCSV(text: string): { cols: string[]; rows: (number | string | null)[][] } {
  const lines = text.trim().split(/\r?\n/);
  const cols = lines[0].split(",").map((s) => s.trim());
  const rows = lines.slice(1).map((l) =>
    l.split(",").map((v) => {
      const t = v.trim();
      if (t === "" || t.toLowerCase() === "na" || t.toLowerCase() === "nan") return null;
      const n = Number(t);
      return isNaN(n) ? t : n;
    }),
  );
  return { cols, rows };
}
