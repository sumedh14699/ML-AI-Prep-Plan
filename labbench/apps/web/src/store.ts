import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface Run {
  id: string;
  at: number;
  lab: string;
  config: Record<string, string | number | boolean>;
  metrics: Record<string, number>;
  note?: string;
}
export interface QuizItem {
  question: string;
  options: string[];
  answer: number;
  explain: string;
  lesson: string;
}
export interface Ablation {
  id: string;
  at: number;
  hypothesis: string;
  change: string;
  baseline: string;
  result: string;
  verdict: "supported" | "rejected" | "unclear";
}
export interface Card {
  box: number; // Leitner box 0..4
  due: number; // timestamp
}

interface State {
  completed: Record<string, boolean>;
  quiz: Record<string, boolean>;
  quizBank: Record<string, QuizItem>;
  notes: Record<string, string>;
  runs: Run[];
  cards: Record<string, Card>;
  checks: Record<string, boolean>;
  ablations: Ablation[];
  theme: "system" | "light" | "dark";
  lastLesson?: string;
  recent?: string[];
  placement?: Record<string, number>;
  toggleComplete: (lessonId: string) => void;
  setQuiz: (key: string, correct: boolean, item?: QuizItem) => void;
  setNote: (lessonId: string, text: string) => void;
  addRun: (r: Omit<Run, "id" | "at">) => void;
  removeRun: (id: string) => void;
  reviewCard: (key: string, knew: boolean) => void;
  setCheck: (key: string, v: boolean) => void;
  addAblation: (a: Omit<Ablation, "id" | "at">) => void;
  removeAblation: (id: string) => void;
  setTheme: (t: State["theme"]) => void;
  setLast: (id: string) => void;
  setPlacement: (p: Record<string, number>) => void;
  reset: () => void;
}

const DAY = 86400000;
const INTERVALS = [0, 1, 3, 7, 16]; // days per Leitner box
const uid = () => Math.random().toString(36).slice(2, 10);

export const useProgress = create<State>()(
  persist(
    (set) => ({
      completed: {},
      quiz: {},
      quizBank: {},
      notes: {},
      runs: [],
      cards: {},
      checks: {},
      ablations: [],
      theme: "system",
      toggleComplete: (id) => set((s) => ({ completed: { ...s.completed, [id]: !s.completed[id] } })),
      setQuiz: (key, correct, item) =>
        set((s) => ({
          quiz: { ...s.quiz, [key]: correct },
          quizBank: item ? { ...s.quizBank, [key]: item } : s.quizBank,
          cards: s.cards[key] ? s.cards : { ...s.cards, [key]: { box: correct ? 1 : 0, due: Date.now() + (correct ? DAY : 0) } },
        })),
      setNote: (id, text) => set((s) => ({ notes: { ...s.notes, [id]: text } })),
      addRun: (r) => set((s) => ({ runs: [{ ...r, id: uid(), at: Date.now() }, ...s.runs].slice(0, 300) })),
      removeRun: (id) => set((s) => ({ runs: s.runs.filter((r) => r.id !== id) })),
      reviewCard: (key, knew) =>
        set((s) => {
          const c = s.cards[key] ?? { box: 0, due: 0 };
          const box = knew ? Math.min(4, c.box + 1) : 0;
          return { cards: { ...s.cards, [key]: { box, due: Date.now() + INTERVALS[box] * DAY } } };
        }),
      setCheck: (key, v) => set((s) => ({ checks: { ...s.checks, [key]: v } })),
      addAblation: (a) => set((s) => ({ ablations: [{ ...a, id: uid(), at: Date.now() }, ...s.ablations] })),
      removeAblation: (id) => set((s) => ({ ablations: s.ablations.filter((a) => a.id !== id) })),
      setTheme: (theme) => set({ theme }),
      setLast: (id) => set((s) => ({ lastLesson: id, recent: [id, ...(s.recent ?? []).filter((x) => x !== id)].slice(0, 8) })),
      setPlacement: (placement) => set({ placement }),
      reset: () => set({ completed: {}, quiz: {}, quizBank: {}, notes: {}, runs: [], cards: {}, checks: {}, ablations: [] }),
    }),
    { name: "labbench-progress-v1", version: 2, migrate: (s) => s as State },
  ),
);
