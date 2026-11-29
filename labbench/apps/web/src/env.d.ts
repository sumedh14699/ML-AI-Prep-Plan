/// <reference types="vite/client" />
declare module "virtual:lesson-texts" {
  const texts: { rel: string; text: string }[];
  export default texts;
}
declare module "*.mdx" {
  import type { ComponentType } from "react";
  export const frontmatter: import("./types").LessonMeta;
  const C: ComponentType<{ components?: Record<string, unknown> }>;
  export default C;
}
