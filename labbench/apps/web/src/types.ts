export interface LessonMeta {
  id: string;
  title: string;
  track: string;
  order: number;
  level: "beginner" | "intermediate" | "advanced";
  tier: 1 | 2 | 3;
  est_minutes: number;
  prereqs?: string[];
  objectives: string[];
}
