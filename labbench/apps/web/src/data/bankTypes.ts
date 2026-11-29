export type Item =
  | { t: "mcq"; q: string; o: string[]; a: number; e: string }
  | { t: "num"; q: string; a: number; tol?: number; unit?: string; hint?: string; e: string }
  | { t: "order"; q: string; steps: string[]; e: string } // steps are given in the CORRECT order
  | { t: "bug"; q: string; code: string[]; a: number; e: string } // a = index of the faulty line
  | { t: "tf"; q: string; s: { text: string; v: boolean; e?: string }[] };

export type Bank = Record<string, Item[]>;

// Terse constructors used by the question banks.
export const mcq = (q: string, o: string[], a: number, e: string): Item => ({ t: "mcq", q, o, a, e });
export const num = (q: string, a: number, e: string, opts: { tol?: number; unit?: string; hint?: string } = {}): Item => ({ t: "num", q, a, e, ...opts });
export const order = (q: string, steps: string[], e: string): Item => ({ t: "order", q, steps, e });
export const bug = (q: string, code: string[], a: number, e: string): Item => ({ t: "bug", q, code, a, e });
export const tf = (q: string, s: [string, boolean, string?][]): Item => ({ t: "tf", q, s: s.map(([text, v, e]) => ({ text, v, e })) });
