import { createContext, useContext } from "react";
export const LessonCtx = createContext<string>("");
export const useLessonId = () => useContext(LessonCtx);
