import { useMemo, useState } from "react";
import { Quiz } from "./Blocks";
import { useProgress } from "../store";
import { BANK } from "../data/bank";
import type { Item } from "../data/bankTypes";

function hash(s: string) {
  let h = 2166136261;
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return h >>> 0;
}
function shuffled<T>(a: T[], seed: string) {
  let h = hash(seed);
  const b = [...a];
  for (let i = b.length - 1; i > 0; i--) {
    h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
    const j = h % (i + 1);
    [b[i], b[j]] = [b[j], b[i]];
  }
  return b;
}

function Shell({ kind, q, children, done, ok, explain }: { kind: string; q: string; children: React.ReactNode; done: boolean; ok: boolean; explain?: string }) {
  return (
    <fieldset className="block quiz practice">
      <legend>
        <span className="tag">{kind}</span>
      </legend>
      <p>{q}</p>
      {children}
      {done && (
        <p className="explain" role="status">
          <b>{ok ? "Correct. " : "Not quite. "}</b>
          {explain}
        </p>
      )}
    </fieldset>
  );
}

function Numeric({ item, k, lesson }: { item: Extract<Item, { t: "num" }>; k: string; lesson: string }) {
  const setQuiz = useProgress((s) => s.setQuiz);
  const [v, setV] = useState("");
  const [res, setRes] = useState<null | boolean>(null);
  const [hint, setHint] = useState(false);
  const check = () => {
    const x = parseFloat(v.replace(",", "."));
    if (isNaN(x)) return;
    const tol = item.tol ?? Math.max(Math.abs(item.a) * 0.03, 1e-9);
    const ok = Math.abs(x - item.a) <= tol;
    setRes(ok);
    setQuiz(`${lesson}:${k}`, ok);
  };
  return (
    <Shell kind="Calculate" q={item.q} done={res !== null} ok={!!res} explain={`${item.e} (answer: ${item.a}${item.unit ? " " + item.unit : ""})`}>
      <div className="row">
        <input aria-label="Your answer" inputMode="decimal" value={v} onChange={(e) => { setV(e.target.value); setRes(null); }} onKeyDown={(e) => e.key === "Enter" && check()} placeholder="Type a number" />
        {item.unit && <span className="muted">{item.unit}</span>}
        <button className="primary" onClick={check} disabled={!v.trim()}>
          Check
        </button>
        {item.hint && !hint && (
          <button className="link" onClick={() => setHint(true)}>
            Hint
          </button>
        )}
      </div>
      {hint && item.hint && <p className="muted small">Hint: {item.hint}</p>}
    </Shell>
  );
}

function Order({ item, k, lesson }: { item: Extract<Item, { t: "order" }>; k: string; lesson: string }) {
  const setQuiz = useProgress((s) => s.setQuiz);
  const [list, setList] = useState(() => {
    let l = shuffled(item.steps, lesson + k);
    if (l.every((s, i) => s === item.steps[i])) l = [...l].reverse();
    return l;
  });
  const [res, setRes] = useState<null | boolean>(null);
  const move = (i: number, d: number) => {
    const j = i + d;
    if (j < 0 || j >= list.length) return;
    const c = [...list];
    [c[i], c[j]] = [c[j], c[i]];
    setList(c);
    setRes(null);
  };
  const check = () => {
    const ok = list.every((s, i) => s === item.steps[i]);
    setRes(ok);
    setQuiz(`${lesson}:${k}`, ok);
  };
  return (
    <Shell kind="Put in order" q={item.q} done={res !== null} ok={!!res} explain={res ? item.e : `${item.e} Correct order: ${item.steps.map((s, i) => `${i + 1}) ${s}`).join("  ")}`}>
      <ol className="orderlist">
        {list.map((s, i) => (
          <li key={s} className={res === null ? "" : s === item.steps[i] ? "okrow" : "badrow"}>
            <span>{s}</span>
            <span className="archbtns">
              <button onClick={() => move(i, -1)} aria-label="Move up" disabled={i === 0}>
                ↑
              </button>
              <button onClick={() => move(i, 1)} aria-label="Move down" disabled={i === list.length - 1}>
                ↓
              </button>
            </span>
          </li>
        ))}
      </ol>
      <button className="primary" onClick={check}>
        Check order
      </button>
    </Shell>
  );
}

function Bug({ item, k, lesson }: { item: Extract<Item, { t: "bug" }>; k: string; lesson: string }) {
  const setQuiz = useProgress((s) => s.setQuiz);
  const [pick, setPick] = useState<number | null>(null);
  const pickLine = (i: number) => {
    if (pick !== null) return;
    setPick(i);
    setQuiz(`${lesson}:${k}`, i === item.a);
  };
  return (
    <Shell kind="Spot the bug" q={item.q} done={pick !== null} ok={pick === item.a} explain={item.e}>
      <div className="buglines">
        {item.code.map((l, i) => (
          <button key={i} className={"bugline " + (pick === null ? "" : i === item.a ? "right" : i === pick ? "wrong" : "")} onClick={() => pickLine(i)} disabled={pick !== null}>
            <span className="ln">{i + 1}</span>
            <code>{l || " "}</code>
          </button>
        ))}
      </div>
    </Shell>
  );
}

function TrueFalse({ item, k, lesson }: { item: Extract<Item, { t: "tf" }>; k: string; lesson: string }) {
  const setQuiz = useProgress((s) => s.setQuiz);
  const [ans, setAns] = useState<Record<number, boolean>>({});
  const [done, setDone] = useState(false);
  const all = item.s.every((_, i) => i in ans);
  const correct = item.s.filter((s, i) => ans[i] === s.v).length;
  const check = () => {
    setDone(true);
    setQuiz(`${lesson}:${k}`, correct === item.s.length);
  };
  return (
    <Shell kind="True or false" q={item.q} done={done} ok={correct === item.s.length} explain={`${correct} of ${item.s.length} right.`}>
      <ul className="tflist">
        {item.s.map((s, i) => (
          <li key={i} className={done ? (ans[i] === s.v ? "okrow" : "badrow") : ""}>
            <span>{s.text}</span>
            <span className="seg">
              {[true, false].map((b) => (
                <button key={String(b)} className={ans[i] === b ? "on" : ""} disabled={done} onClick={() => setAns((a) => ({ ...a, [i]: b }))}>
                  {b ? "True" : "False"}
                </button>
              ))}
            </span>
            {done && s.e && <small className="muted">{s.v ? "True: " : "False: "}{s.e}</small>}
          </li>
        ))}
      </ul>
      {!done ? (
        <button className="primary" disabled={!all} onClick={check}>
          Check
        </button>
      ) : (
        <button onClick={() => { setAns({}); setDone(false); }}>Try again</button>
      )}
    </Shell>
  );
}

/** Data-driven extra practice for a lesson, plus a mastery summary. */
export function Practice({ lessonId }: { lessonId: string }) {
  const items = BANK[lessonId];
  const quiz = useProgress((s) => s.quiz);
  if (!items?.length) return null;
  const keys = items.map((_, i) => `p${i + 1}`);
  const answered = keys.filter((k) => `${lessonId}:${k}` in quiz).length;
  const right = keys.filter((k) => quiz[`${lessonId}:${k}`]).length;
  return (
    <section className="practice-section">
      <h2>Practice: {items.length} more challenges</h2>
      <div className="mastery" aria-label={`${right} correct of ${items.length}`}>
        <div className="progressbar">
          <span style={{ width: `${(right / items.length) * 100}%` }} />
        </div>
        <small className="muted">
          {answered}/{items.length} attempted · {right} correct{right === items.length ? " · Mastered 🎉" : ""}
        </small>
      </div>
      {items.map((it, i) => {
        const k = `p${i + 1}`;
        switch (it.t) {
          case "mcq":
            return <Quiz key={k} id={k} question={it.q} options={it.o} answer={it.a} explain={it.e} />;
          case "num":
            return <Numeric key={k} item={it} k={k} lesson={lessonId} />;
          case "order":
            return <Order key={k} item={it} k={k} lesson={lessonId} />;
          case "bug":
            return <Bug key={k} item={it} k={k} lesson={lessonId} />;
          case "tf":
            return <TrueFalse key={k} item={it} k={k} lesson={lessonId} />;
        }
      })}
    </section>
  );
}

export const _internal = { useMemo };
