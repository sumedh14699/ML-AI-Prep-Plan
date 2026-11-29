import { rng, gauss } from "./rng";

export type Act = "relu" | "tanh" | "sigmoid" | "linear";
const F: Record<Act, (z: number) => number> = {
  relu: (z) => (z > 0 ? z : 0),
  tanh: Math.tanh,
  sigmoid: (z) => 1 / (1 + Math.exp(-z)),
  linear: (z) => z,
};
const dF = (a: Act, z: number, y: number) =>
  a === "relu" ? (z > 0 ? 1 : 0) : a === "tanh" ? 1 - y * y : a === "sigmoid" ? y * (1 - y) : 1;

const zerosLike = (W: number[][][]) => W.map((m) => m.map((r) => r.map(() => 0)));
const zerosB = (B: number[][]) => B.map((r) => r.map(() => 0));

/** A tiny dense neural network with backprop, SGD/Adam and L2. Single output. */
export class MLP {
  W: number[][][] = [];
  B: number[][] = [];
  private mW: number[][][];
  private vW: number[][][];
  private mB: number[][];
  private vB: number[][];
  private t = 0;
  mask: number[][][] | null = null; // for pruning: 0 removes a weight
  frozen = 0; // number of leading weight layers that are not updated

  constructor(
    public sizes: number[],
    public act: Act = "tanh",
    public out: "sigmoid" | "linear" = "sigmoid",
    seed = 1,
    initScale = 1,
  ) {
    const r = rng(seed);
    for (let l = 0; l < sizes.length - 1; l++) {
      const nin = sizes[l],
        nout = sizes[l + 1];
      const s = Math.sqrt((act === "relu" ? 2 : 1) / nin) * initScale;
      this.W.push(Array.from({ length: nout }, () => Array.from({ length: nin }, () => gauss(r) * s)));
      this.B.push(Array(nout).fill(act === "relu" ? 0.01 : 0));
    }
    this.mW = zerosLike(this.W);
    this.vW = zerosLike(this.W);
    this.mB = zerosB(this.B);
    this.vB = zerosB(this.B);
  }

  forward(x: number[]) {
    const Z: number[][] = [];
    const A: number[][] = [x];
    let a = x;
    const L = this.W.length;
    for (let l = 0; l < L; l++) {
      const act = l === L - 1 ? this.out : this.act;
      const z = this.W[l].map((row, j) => row.reduce((s, w, i) => s + w * a[i], this.B[l][j]));
      a = z.map((v) => F[act](v));
      Z.push(z);
      A.push(a);
    }
    return { Z, A };
  }

  predict(x: number[]) {
    return this.forward(x).A[this.W.length][0];
  }

  /** One gradient step on (X, Y). Returns the mean loss before the step. */
  train(X: number[][], Y: number[], lr: number, opt: "sgd" | "momentum" | "adam" = "adam", l2 = 0): number {
    const L = this.W.length;
    const gW = zerosLike(this.W);
    const gB = zerosB(this.B);
    let loss = 0;
    for (let n = 0; n < X.length; n++) {
      const { Z, A } = this.forward(X[n]);
      const a = A[L][0];
      const y = Y[n];
      if (this.out === "sigmoid") {
        const ac = Math.min(1 - 1e-7, Math.max(1e-7, a));
        loss += -(y * Math.log(ac) + (1 - y) * Math.log(1 - ac));
      } else loss += (a - y) ** 2;
      let delta = [a - y];
      for (let l = L - 1; l >= 0; l--) {
        const prev = A[l];
        for (let j = 0; j < delta.length; j++) {
          gB[l][j] += delta[j];
          for (let i = 0; i < prev.length; i++) gW[l][j][i] += delta[j] * prev[i];
        }
        if (l > 0) {
          const nd = new Array(prev.length).fill(0);
          for (let i = 0; i < prev.length; i++) {
            let s = 0;
            for (let j = 0; j < delta.length; j++) s += this.W[l][j][i] * delta[j];
            nd[i] = s * dF(this.act, Z[l - 1][i], A[l][i]);
          }
          delta = nd;
        }
      }
    }
    const N = X.length || 1;
    this.t++;
    const b1 = 0.9,
      b2 = 0.999,
      eps = 1e-8;
    for (let l = 0; l < L; l++) {
      if (l < this.frozen) continue; // frozen (pretrained) layers keep their weights
      for (let j = 0; j < this.W[l].length; j++) {
        for (let i = 0; i < this.W[l][j].length; i++) {
          if (this.mask && this.mask[l][j][i] === 0) {
            this.W[l][j][i] = 0;
            continue;
          }
          const g = gW[l][j][i] / N + l2 * this.W[l][j][i];
          this.W[l][j][i] -= this.step(g, lr, opt, this.mW[l][j], this.vW[l][j], i, b1, b2, eps);
        }
        const gb = gB[l][j] / N;
        this.B[l][j] -= this.step(gb, lr, opt, this.mB[l], this.vB[l], j, b1, b2, eps);
      }
    }
    return loss / N;
  }

  private step(g: number, lr: number, opt: string, m: number[], v: number[], i: number, b1: number, b2: number, eps: number) {
    if (opt === "sgd") return lr * g;
    if (opt === "momentum") {
      m[i] = 0.9 * m[i] + g;
      return lr * m[i];
    }
    m[i] = b1 * m[i] + (1 - b1) * g;
    v[i] = b2 * v[i] + (1 - b2) * g * g;
    const mh = m[i] / (1 - b1 ** this.t);
    const vh = v[i] / (1 - b2 ** this.t);
    return (lr * mh) / (Math.sqrt(vh) + eps);
  }

  paramCount() {
    return this.W.reduce((s, m, l) => s + m.length * m[0].length + this.B[l].length, 0);
  }
}
