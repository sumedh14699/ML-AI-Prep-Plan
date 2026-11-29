import { lazy, type ComponentType, type LazyExoticComponent } from "react";
import { parse } from "yaml";
import type { LessonMeta } from "./types";

type MDXComp = ComponentType<{ components?: Record<string, unknown> }>;

// Raw text (from a small Vite plugin) gives us metadata, search and tutor context without loading every lesson's code.
import texts from "virtual:lesson-texts";
const mods = import.meta.glob<{ default: MDXComp }>("@content/**/index.mdx");
const raw: Record<string, string> = {};
for (const t of texts) {
  const key = Object.keys(mods).find((k) => k.endsWith("/" + t.rel));
  if (key) raw[key] = t.text;
}

export interface LessonEntry {
  meta: LessonMeta;
  path: string;
  text: string;
  Component: LazyExoticComponent<MDXComp>;
}

function plain(mdx: string) {
  return mdx
    .replace(/^---[\s\S]*?---/, "")
    .replace(/<[A-Z][\s\S]*?(\/>|>)/g, " ")
    .replace(/<\/[A-Z]\w*>/g, " ")
    .replace(/[#*`|]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export const lessons: LessonEntry[] = Object.entries(raw)
  .map(([path, text]) => {
    const fm = text.match(/^---\r?\n([\s\S]*?)\r?\n---/);
    const meta = parse(fm ? fm[1] : "") as LessonMeta;
    // Guard against YAML turning "a: b" list items into objects.
    if (meta && Array.isArray(meta.objectives))
      meta.objectives = meta.objectives.map((o: unknown) =>
        typeof o === "string" ? o : Object.entries(o as Record<string, unknown>).map(([k, v]) => `${k}: ${v}`).join(", "),
      );
    return { meta, path, text: plain(text), Component: lazy(mods[path]) };
  })
  .filter((l) => l.meta && l.meta.id)
  .sort((a, b) => a.meta.track.localeCompare(b.meta.track, undefined, { numeric: true }) || a.meta.order - b.meta.order);

export const getLesson = (id: string) => lessons.find((l) => l.meta.id === id);
export const tracks = [...new Set(lessons.map((l) => l.meta.track))];

export function neighbors(id: string) {
  const i = lessons.findIndex((l) => l.meta.id === id);
  return { prev: lessons[i - 1], next: lessons[i + 1] };
}

export function searchLessons(q: string, limit = 12) {
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return [];
  return lessons
    .map((l) => {
      const title = l.meta.title.toLowerCase();
      const body = l.text.toLowerCase();
      let score = 0;
      for (const t of terms) {
        if (title.includes(t)) score += 10;
        const m = body.split(t).length - 1;
        score += Math.min(m, 8);
      }
      return { l, score };
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map((x) => x.l);
}
