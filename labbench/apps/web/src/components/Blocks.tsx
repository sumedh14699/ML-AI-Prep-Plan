import { useMemo, useState, type ReactNode } from "react";
import { useProgress } from "../store";
import { useLessonId } from "../lessonContext";

export function Callout({ kind = "note", title, children }: { kind?: "note" | "warn" | "deeper" | "tip"; title?: string; children: ReactNode }) {
  if (kind === "deeper") {
    return (
      <details className="block callout deeper">
        <summary>Go deeper{title ? `: ${title}` : ""}</summary>
        {children}
      </details>
    );
  }
  return (
    <aside className={"block callout " + kind}>
      <strong>{title ?? (kind === "warn" ? "Careful" : kind === "tip" ? "Tip" : "Note")}</strong>
      {children}
    </aside>
  );
}

export function Quiz({ id, question, options, answer, explain }: { id: string; question: string; options: string[]; answer: number; explain: string }) {
  const lessonId = useLessonId();
  const setQuiz = useProgress((s) => s.setQuiz);
  const [pick, setPick] = useState<number | null>(null);
  const done = pick !== null;
  // Stable per-question shuffle so the correct option isn't always in the same position.
  const order = useMemo(() => {
    let h = 2166136261;
    for (const ch of question) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
    const idx = options.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      const j = (h >>> 0) % (i + 1);
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    return idx;
  }, [question, options.length]);
  return (
    <fieldset className="block quiz">
      <legend>
        <span className="tag">Quiz</span>
      </legend>
      <p>{question}</p>
      {order.map((i) => [options[i], i] as const).map(([o, i]) => (
        <button
          key={i}
          disabled={done}
          className={"opt " + (done ? (i === answer ? "right" : i === pick ? "wrong" : "") : "")}
          onClick={() => {
            setPick(i);
            setQuiz(`${lessonId}:${id}`, i === answer, { question, options, answer, explain, lesson: lessonId });
          }}
        >
          {o}
        </button>
      ))}
      {done && (
        <p className="explain" role="status">
          {pick === answer ? "Correct. " : "Not quite. "}
          {explain}
          <button className="link" onClick={() => setPick(null)}>
            Try again
          </button>
        </p>
      )}
    </fieldset>
  );
}

export function BreakIt({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="block breakit">
      <h4>
        <span className="tag warn">Break it</span> {title}
      </h4>
      {children}
    </section>
  );
}

export function Innovate({ children }: { children: ReactNode }) {
  return (
    <section className="block innovate">
      <h4>
        <span className="tag ok">Innovate</span> Try your own twist
      </h4>
      {children}
    </section>
  );
}

/** Predict-then-reveal: the learner commits to a guess before seeing the answer. */
export function Predict({ question, children }: { question: string; children: ReactNode }) {
  const [guess, setGuess] = useState("");
  const [shown, setShown] = useState(false);
  return (
    <section className="block predict">
      <h4>
        <span className="tag">Predict</span> {question}
      </h4>
      {!shown ? (
        <div className="row">
          <input aria-label="Your prediction" value={guess} onChange={(e) => setGuess(e.target.value)} placeholder="Write your guess first…" />
          <button className="primary" disabled={!guess.trim()} onClick={() => setShown(true)}>
            Reveal
          </button>
        </div>
      ) : (
        <>
          <p className="muted">Your guess: {guess}</p>
          <div>{children}</div>
        </>
      )}
    </section>
  );
}

/** Explain one idea at three levels. */
export function ThreeWays({ eli5, practitioner, math }: { eli5: ReactNode; practitioner: ReactNode; math: ReactNode }) {
  const [t, setT] = useState<"Simple" | "Practitioner" | "Math">("Simple");
  return (
    <section className="block threeways">
      <div className="seg">
        {(["Simple", "Practitioner", "Math"] as const).map((k) => (
          <button key={k} className={t === k ? "on" : ""} onClick={() => setT(k)}>
            {k}
          </button>
        ))}
      </div>
      <div className="tw-body">{t === "Simple" ? eli5 : t === "Practitioner" ? practitioner : math}</div>
    </section>
  );
}
