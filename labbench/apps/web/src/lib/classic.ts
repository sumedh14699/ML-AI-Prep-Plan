import type { P } from "./datasets";
import { rng, sigmoid } from "./rng";

/* ---------- feature maps ---------- */
export interface FeatSet {
  sq?: boolean;
  cross?: boolean;
  sin?: boolean;
}
export function feats(x: number, y: number, f: FeatSet = {}) {
  const v = [x, y];
  if (f.sq) v.push(x * x, y * y);
  if (f.cross) v.push(x * y);
  if (f.sin) v.push(Math.sin(3 * x), Math.sin(3 * y));
  return v;
}

/* ---------- logistic regression (gradient descent) ---------- */
export class LogReg {
  w: number[] = [];
  b = 0;
  constructor(public f: FeatSet = {}) {}
  prob(x: number, y: number) {
    const v = feats(x, y, this.f);
    if (this.w.length !== v.length) this.w = new Array(v.length).fill(0);
    return sigmoid(v.reduce((s, xi, i) => s + xi * this.w[i], this.b));
  }
  step(pts: P[], lr = 0.5, l2 = 0) {
    const d = feats(0, 0, this.f).length;
    if (this.w.length !== d) this.w = new Array(d).fill(0);
    const g = new Array(d).fill(0);
    let gb = 0,
      loss = 0;
    for (const p of pts) {
      const v = feats(p.x, p.y, this.f);
      const a = sigmoid(v.reduce((s, xi, i) => s + xi * this.w[i], this.b));
      const e = a - p.c;
      loss += -(p.c * Math.log(a + 1e-9) + (1 - p.c) * Math.log(1 - a + 1e-9));
      v.forEach((xi, i) => (g[i] += e * xi));
      gb += e;
    }
    const n = pts.length || 1;
    this.w = this.w.map((w, i) => w - lr * (g[i] / n + l2 * w));
    this.b -= (lr * gb) / n;
    return loss / n;
  }
}

/* ---------- k nearest neighbours ---------- */
export function knn(pts: P[], x: number, y: number, k: number) {
  const d = pts.map((p, i) => ({ i, d: (p.x - x) ** 2 + (p.y - y) ** 2 })).sort((a, b) => a.d - b.d);
  const nb = d.slice(0, Math.min(k, d.length));
  const p1 = nb.filter((n) => pts[n.i].c === 1).length / Math.max(1, nb.length);
  return { p: p1, neighbors: nb.map((n) => n.i) };
}

/* ---------- decision tree (CART, Gini) ---------- */
export type TreeNode =
  | { leaf: true; p: number; n: number }
  | { leaf: false; feat: 0 | 1; thr: number; left: TreeNode; right: TreeNode; n: number; gini: number };

const gini = (pts: P[]) => {
  if (!pts.length) return 0;
  const p = pts.filter((q) => q.c === 1).length / pts.length;
  return 1 - p * p - (1 - p) * (1 - p);
};

export function buildTree(pts: P[], maxDepth: number, minLeaf = 2, r?: () => number, depth = 0): TreeNode {
  const p = pts.length ? pts.filter((q) => q.c === 1).length / pts.length : 0.5;
  if (depth >= maxDepth || pts.length < 2 * minLeaf || p === 0 || p === 1) return { leaf: true, p, n: pts.length };
  let best: { feat: 0 | 1; thr: number; score: number } | null = null;
  const featsToTry: (0 | 1)[] = r ? [r() < 0.5 ? 0 : 1] : [0, 1];
  for (const f of featsToTry) {
    const vals = pts.map((q) => (f === 0 ? q.x : q.y)).sort((a, b) => a - b);
    const stepN = Math.max(1, Math.floor(vals.length / 40));
    for (let i = minLeaf; i < vals.length - minLeaf; i += stepN) {
      const thr = (vals[i - 1] + vals[i]) / 2;
      const L = pts.filter((q) => (f === 0 ? q.x : q.y) < thr);
      const R = pts.filter((q) => (f === 0 ? q.x : q.y) >= thr);
      if (L.length < minLeaf || R.length < minLeaf) continue;
      const score = (L.length * gini(L) + R.length * gini(R)) / pts.length;
      if (!best || score < best.score) best = { feat: f, thr, score };
    }
  }
  if (!best) return { leaf: true, p, n: pts.length };
  const L = pts.filter((q) => (best!.feat === 0 ? q.x : q.y) < best!.thr);
  const R = pts.filter((q) => (best!.feat === 0 ? q.x : q.y) >= best!.thr);
  return {
    leaf: false,
    feat: best.feat,
    thr: best.thr,
    n: pts.length,
    gini: gini(pts),
    left: buildTree(L, maxDepth, minLeaf, r, depth + 1),
    right: buildTree(R, maxDepth, minLeaf, r, depth + 1),
  };
}

export function predictTree(t: TreeNode, x: number, y: number): number {
  while (!t.leaf) t = (t.feat === 0 ? x : y) < t.thr ? t.left : t.right;
  return t.p;
}

export function treeDepth(t: TreeNode): number {
  return t.leaf ? 0 : 1 + Math.max(treeDepth(t.left), treeDepth(t.right));
}
export function treeLeaves(t: TreeNode): number {
  return t.leaf ? 1 : treeLeaves(t.left) + treeLeaves(t.right);
}

export function buildForest(pts: P[], nTrees: number, depth: number, seed = 1) {
  const r = rng(seed);
  return Array.from({ length: nTrees }, () => {
    const boot = Array.from({ length: pts.length }, () => pts[Math.floor(r() * pts.length)]);
    return buildTree(boot, depth, 2, r);
  });
}
export const predictForest = (f: TreeNode[], x: number, y: number) =>
  f.reduce((s, t) => s + predictTree(t, x, y), 0) / Math.max(1, f.length);

/* ---------- linear algebra helpers ---------- */
export function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / (M[i][i] || 1e-12));
}

/** Polynomial least squares with ridge penalty. Returns coefficients c0..cd. */
export function polyfit(xs: number[], ys: number[], deg: number, lambda = 0) {
  const d = deg + 1;
  const A = Array.from({ length: d }, () => new Array(d).fill(0));
  const b = new Array(d).fill(0);
  xs.forEach((x, n) => {
    const pw = Array.from({ length: d }, (_, i) => x ** i);
    for (let i = 0; i < d; i++) {
      b[i] += pw[i] * ys[n];
      for (let j = 0; j < d; j++) A[i][j] += pw[i] * pw[j];
    }
  });
  for (let i = 1; i < d; i++) A[i][i] += lambda;
  return solve(A, b);
}
export const polyval = (c: number[], x: number) => c.reduce((s, ci, i) => s + ci * x ** i, 0);

/* ---------- PCA for 2D ---------- */
export function pca2(pts: { x: number; y: number }[]) {
  const n = pts.length;
  const mx = pts.reduce((s, p) => s + p.x, 0) / n;
  const my = pts.reduce((s, p) => s + p.y, 0) / n;
  let a = 0,
    b = 0,
    c = 0;
  for (const p of pts) {
    a += (p.x - mx) ** 2;
    b += (p.x - mx) * (p.y - my);
    c += (p.y - my) ** 2;
  }
  a /= n;
  b /= n;
  c /= n;
  const tr = a + c,
    det = a * c - b * b;
  const l1 = tr / 2 + Math.sqrt((tr * tr) / 4 - det);
  const l2 = tr / 2 - Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const angle = Math.atan2(l1 - a, b || 1e-12);
  return { mx, my, l1, l2, angle, cov: [a, b, c] };
}
