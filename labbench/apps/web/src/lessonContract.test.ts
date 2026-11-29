import { describe, it, expect } from "vitest";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { parse } from "yaml";

const root = join(__dirname, "../../../content");
const src = readFileSync(join(__dirname, "components/registry.ts"), "utf8");
const KNOWN = new Set([...src.matchAll(/"([A-Z][A-Za-z]+)"/g)].map((m) => m[1]).concat(["CodeCell", "Diagram", "Callout", "Quiz", "BreakIt", "Innovate", "Predict", "ThreeWays"]));
const INTERACTIVE = [...KNOWN].filter((n) => !["Diagram", "Callout", "Quiz", "BreakIt", "Innovate", "Predict", "ThreeWays"].includes(n));

function findLessons(dir: string): string[] {
  return readdirSync(dir).flatMap((f) => {
    const p = join(dir, f);
    return statSync(p).isDirectory() ? findLessons(p) : f === "index.mdx" ? [p] : [];
  });
}

const files = findLessons(root);
const metas = files.map((f) => {
  const t = readFileSync(f, "utf8");
  const fm = t.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  return { f, t, meta: parse(fm ? fm[1] : "") as Record<string, any> };
});
const ids = new Set(metas.map((m) => m.meta.id));

describe("lesson contract", () => {
  it("finds lessons", () => expect(files.length).toBeGreaterThan(100));
  it("has unique ids", () => expect(ids.size).toBe(files.length));
  for (const { f, t, meta } of metas) {
    const name = f.split(/[\\/]/).slice(-2)[0];
    it(`${name}: required metadata and blocks`, () => {
      for (const key of ["id", "title", "track", "order", "level", "tier", "est_minutes", "objectives"]) expect(meta[key], `frontmatter ${key}`).toBeDefined();
      for (const o of meta.objectives) expect(typeof o, `objective must be text (quote it if it contains ': '): ${JSON.stringify(o)}`).toBe("string");
      expect(typeof meta.title).toBe("string");
      expect(t, "diagram").toMatch(/<Diagram/);
      expect(INTERACTIVE.some((n) => t.includes("<" + n)), "at least one runnable/interactive block").toBe(true);
      expect(t, "break it").toMatch(/<BreakIt/);
      expect(t, "quiz").toMatch(/<Quiz/);
      expect(t, "innovate").toMatch(/<Innovate/);
    });
    it(`${name}: prerequisites exist`, () => {
      for (const p of meta.prereqs ?? []) expect(ids.has(p), `prereq ${p}`).toBe(true);
    });
    it(`${name}: only known components`, () => {
      const used = [...t.matchAll(/<([A-Z][A-Za-z]+)/g)].map((m) => m[1]);
      for (const u of used) expect(KNOWN.has(u), `unknown component <${u}>`).toBe(true);
    });
  }
  it("every lesson has a valid practice bank", async () => {
    const { BANK } = await import("./data/bank");
    const unknown = Object.keys(BANK).filter((k) => !ids.has(k));
    expect(unknown, "bank entries for unknown lessons").toEqual([]);
    const problems: string[] = [];
    for (const id of ids as Set<string>) {
      const items = BANK[id] ?? [];
      if (items.length < 3) problems.push(`${id}: only ${items.length} practice items`);
      items.forEach((it, i) => {
        const w = `${id}#${i + 1}`;
        if (!it.q && it.t !== "tf") problems.push(`${w}: empty question`);
        if (it.t === "mcq" && (it.o.length < 2 || it.a < 0 || it.a >= it.o.length || new Set(it.o).size !== it.o.length)) problems.push(`${w}: bad options`);
        if (it.t === "num" && !isFinite(it.a)) problems.push(`${w}: bad number`);
        if (it.t === "order" && (it.steps.length < 3 || new Set(it.steps).size !== it.steps.length)) problems.push(`${w}: bad order steps`);
        if (it.t === "bug" && (it.a < 0 || it.a >= it.code.length)) problems.push(`${w}: bad bug index`);
        if (it.t === "tf" && (it.s.length < 2 || !it.s.some((s) => s.v) || !it.s.some((s) => !s.v))) problems.push(`${w}: tf needs both true and false statements`);
      });
    }
    expect(problems).toEqual([]);
  });
  it("glossary and decision links point to real lessons", () => {
    const refs = [
      ...readFileSync(join(__dirname, "data/glossary.ts"), "utf8").matchAll(/lesson: "([^"]+)"/g),
      ...[...readFileSync(join(__dirname, "data/decisions.ts"), "utf8").matchAll(/lessons: \[([^\]]*)\]/g)].flatMap((m) => [...m[1].matchAll(/"([^"]+)"/g)]),
    ].map((m) => m[1]);
    const missing = [...new Set(refs.filter((r) => !ids.has(r)))];
    expect(missing).toEqual([]);
  });
});
